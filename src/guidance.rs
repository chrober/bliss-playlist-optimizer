//! Host for optional optimizer guidance addons.
//!
//! Addons are deliberately process-isolated. The optimizer sends versioned
//! JSONL requests to a trusted executable and treats timeouts, malformed
//! responses, and provider failures as neutral guidance. This keeps the core
//! Bliss route search independent of network clients, LMS APIs, and provider
//! implementation details.

use bliss_playlist_guidance_spi::policy::{target_share_multiplier, GuidancePolicyEntry};
use bliss_playlist_guidance_spi::{
    Anchor, ArtifactDescriptor, Candidate, Diagnostics, GuidanceRequest, GuidanceResponse,
    GuidanceScope, GuidanceSignal, Manifest, ResourceDescriptor, ScoreContext, V3Explanation,
    V3GuidanceRequest, V3NegotiationReport, PROTOCOL_NAME, SPI_VERSION, V3_PROTOCOL_NAME,
    V3_SPI_VERSION,
};
#[cfg(test)]
use bliss_playlist_guidance_spi::{Capability, ChannelDescriptor};
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

use super::GuidanceAddonConfig;

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(2);
const LOG_EVENTS_KEY: &str = "log_events_v1";
const LOG_EVENT_VERSION: &str = "guidance_log_event_v1";
const MAX_LOG_EVENTS: usize = 64;
const MAX_LOG_EVENT_BYTES: usize = 16 * 1024;
const PROVIDER_ENV_KEY: &str = "BLISS_GUIDANCE_PROVIDER_ENV_V1";
const MAX_PROVIDER_ENV_BYTES: usize = 16 * 1024;
type ProviderEnvironments = BTreeMap<String, BTreeMap<String, String>>;

fn provider_environments() -> Result<Option<ProviderEnvironments>, &'static str> {
    let Some(value) = std::env::var_os(PROVIDER_ENV_KEY) else {
        return Ok(None);
    };
    let value = value
        .into_string()
        .map_err(|_| "invalid provider environment")?;
    if value.len() > MAX_PROVIDER_ENV_BYTES {
        return Err("provider environment is too large");
    }
    let values: ProviderEnvironments =
        serde_json::from_str(&value).map_err(|_| "invalid provider environment")?;
    if values.len() > 64 {
        return Err("too many provider environments");
    }
    for (provider, environment) in &values {
        if provider.is_empty()
            || provider.len() > 128
            || environment.len() > 64
            || !provider
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.'))
        {
            return Err("invalid provider environment");
        }
        for (key, value) in environment {
            if key.is_empty()
                || key.len() > 128
                || key.eq_ignore_ascii_case(PROVIDER_ENV_KEY)
                || !key.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
                || value.contains('\0')
            {
                return Err("invalid provider environment");
            }
        }
    }
    Ok(Some(values))
}
#[allow(dead_code)] // Used by the Task 5 shared planner boundary.
const GUIDANCE_CAP: f64 = 0.75;

#[derive(Clone, Debug, serde::Serialize)]
pub(crate) struct AddonDiagnostic {
    pub configured_id: String,
    pub provider_id: Option<String>,
    pub state: &'static str,
    pub message: Option<String>,
    pub prepared: bool,
    pub score_batches: u64,
    pub returned_signals: u64,
    pub accepted_signals: u64,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub log_events_v1: Vec<Value>,
}

#[derive(Clone, Debug)]
pub(crate) struct ProviderPreparation {
    pub artifacts: Vec<ArtifactDescriptor>,
    pub resources: Vec<ResourceDescriptor>,
    pub resources_v3: Option<Vec<bliss_playlist_guidance_spi::V3ResourceDescriptor>>,
    pub anchors: Vec<Anchor>,
}

#[allow(dead_code)] // Constructed by the Task 5 shared planner boundary.
#[derive(Clone, Debug, Default)]
pub(crate) struct GuidanceWeights {
    by_provider_channel: BTreeMap<(String, String), f64>,
    target_by_provider_channel: BTreeMap<(String, String), u8>,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct TargetShareDiagnostic {
    pub provider_id: String,
    pub channel: String,
    pub target_percent: u8,
    pub supported_candidate_count: usize,
    pub multiplier: f64,
}

struct TargetShareDetails {
    provider_id: String,
    channel: String,
    target_percent: u8,
    supported: BTreeSet<usize>,
    multiplier: f64,
}

fn has_positive_support(
    items: Option<&Vec<AppliedGuidanceContribution>>,
    provider_id: &str,
    channel: &str,
) -> bool {
    items.is_some_and(|items| {
        items.iter().any(|item| {
            item.provider_id == provider_id && item.channel == channel && item.contribution > 0.0
        })
    })
}

impl GuidanceWeights {
    pub(crate) fn from_policy(policy: &[GuidancePolicyEntry]) -> Self {
        Self {
            by_provider_channel: policy
                .iter()
                .map(|entry| {
                    (
                        (entry.provider_id.clone(), entry.channel.clone()),
                        entry.bounded_weight(),
                    )
                })
                .collect(),
            target_by_provider_channel: policy
                .iter()
                .filter_map(|entry| {
                    entry
                        .target_percent
                        .filter(|target| *target > 0)
                        .map(|target| ((entry.provider_id.clone(), entry.channel.clone()), target))
                })
                .collect(),
        }
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.by_provider_channel
            .values()
            .any(|weight| *weight != 0.0)
    }

    pub(crate) fn has_target_shares(&self) -> bool {
        !self.target_by_provider_channel.is_empty()
    }

    /// Finds the smallest Bliss-ranked prefix that gives every configured
    /// target channel enough supported alternatives to plausibly meet its
    /// requested share. The provider can still be unavailable or have too few
    /// matches; in that case the complete supplied discovery pool is retained
    /// and the caller reports that limitation explicitly.
    pub(crate) fn target_share_minimum_pool_limit(
        &self,
        candidates: &[usize],
        contributions: &BTreeMap<usize, Vec<AppliedGuidanceContribution>>,
        requested_selection_count: usize,
        minimum_pool_limit: usize,
    ) -> usize {
        let minimum_pool_limit = minimum_pool_limit.min(candidates.len());
        if candidates.is_empty() || self.target_by_provider_channel.is_empty() {
            return minimum_pool_limit;
        }

        let required = self
            .target_by_provider_channel
            .iter()
            .map(|(channel, target_percent)| {
                let target_count = requested_selection_count
                    .saturating_mul(usize::from(*target_percent))
                    .div_ceil(100);
                (channel.clone(), target_count)
            })
            .collect::<BTreeMap<_, _>>();
        let mut supported = required
            .keys()
            .cloned()
            .map(|channel| (channel, 0_usize))
            .collect::<BTreeMap<_, _>>();

        for (index, candidate) in candidates.iter().copied().enumerate() {
            let items = contributions.get(&candidate);
            for channel in required.keys() {
                let has_support = has_positive_support(items, &channel.0, &channel.1);
                if has_support {
                    *supported.entry(channel.clone()).or_default() += 1;
                }
            }
            let prefix_length = index + 1;
            if prefix_length >= minimum_pool_limit
                && required.iter().all(|(channel, target)| {
                    supported.get(channel).copied().unwrap_or_default() >= *target
                })
            {
                return prefix_length;
            }
        }
        candidates.len()
    }

    fn weight(&self, provider_id: &str, channel: &str) -> f64 {
        self.by_provider_channel
            .get(&(provider_id.to_owned(), channel.to_owned()))
            .copied()
            .unwrap_or(0.0)
    }

    fn target_share_details(
        &self,
        candidates: &[usize],
        contributions: &BTreeMap<usize, Vec<AppliedGuidanceContribution>>,
    ) -> Vec<TargetShareDetails> {
        let pool_size = candidates.len();
        self.target_by_provider_channel
            .iter()
            .map(|((provider_id, channel), target_percent)| {
                let mut supported_base_weight = 0.0_f64;
                let mut other_base_weight = 0.0_f64;
                let mut supported = BTreeSet::new();
                for (rank, candidate) in candidates.iter().copied().enumerate() {
                    let rank_fraction = if pool_size > 1 {
                        rank as f64 / (pool_size - 1) as f64
                    } else {
                        0.0
                    };
                    // Identical to BlissMixer's candidate-selection base curve:
                    // the least acoustically suitable member of the pool retains
                    // one tenth of the top member's base weight.
                    let base_weight = (-std::f64::consts::LN_10 * rank_fraction).exp();
                    if has_positive_support(contributions.get(&candidate), provider_id, channel) {
                        supported.insert(candidate);
                        supported_base_weight += base_weight;
                    } else {
                        other_base_weight += base_weight;
                    }
                }
                let multiplier = target_share_multiplier(
                    *target_percent,
                    supported_base_weight,
                    other_base_weight,
                );
                TargetShareDetails {
                    provider_id: provider_id.clone(),
                    channel: channel.clone(),
                    target_percent: *target_percent,
                    supported,
                    multiplier,
                }
            })
            .collect()
    }

    pub(crate) fn target_share_diagnostics(
        &self,
        candidates: &[usize],
        contributions: &BTreeMap<usize, Vec<AppliedGuidanceContribution>>,
    ) -> Vec<TargetShareDiagnostic> {
        self.target_share_details(candidates, contributions)
            .into_iter()
            .map(|details| TargetShareDiagnostic {
                provider_id: details.provider_id,
                channel: details.channel,
                target_percent: details.target_percent,
                supported_candidate_count: details.supported.len(),
                multiplier: details.multiplier,
            })
            .collect()
    }

    /// Returns DSTM-style per-candidate multipliers for channels configured
    /// as best-effort target shares.  The caller supplies an already
    /// Bliss-ranked, bounded candidate pool: a target may change selection
    /// inside this pool but can never nominate a candidate outside it.
    pub(crate) fn target_share_weights(
        &self,
        candidates: &[usize],
        contributions: &BTreeMap<usize, Vec<AppliedGuidanceContribution>>,
    ) -> BTreeMap<usize, f64> {
        let mut weights = candidates
            .iter()
            .copied()
            .map(|candidate| (candidate, 1.0))
            .collect::<BTreeMap<_, _>>();
        if candidates.is_empty() || self.target_by_provider_channel.is_empty() {
            return weights;
        }

        for details in self.target_share_details(candidates, contributions) {
            for candidate in details.supported {
                *weights.entry(candidate).or_insert(1.0) *= details.multiplier;
            }
        }
        weights
    }
}

#[derive(Clone, Debug)]
struct ProviderSignal {
    provider_id: String,
    signal: GuidanceSignal,
    explanations: Vec<V3Explanation>,
}

/// A provider signal that survived policy weighting and changed an already
/// Bliss-qualified candidate's score. This is emitted with selected results so
/// hosts can explain an actual selection without recreating provider logic.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct AppliedGuidanceContribution {
    pub provider_id: String,
    pub channel: String,
    pub scope: GuidanceScope,
    pub signal_score: f64,
    pub confidence: f64,
    pub policy_weight: f64,
    pub contribution: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rationale: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub explanations: Vec<V3Explanation>,
}

#[allow(dead_code)] // Consumed by the Task 5 shared planner boundary.
#[derive(Clone, Debug, Default)]
pub(crate) struct GuidanceBatch {
    pub adjustment_by_candidate: BTreeMap<usize, f64>,
    pub contributions_by_candidate: BTreeMap<usize, Vec<AppliedGuidanceContribution>>,
    pub observed: u64,
    pub applied: u64,
    pub diagnostics: Vec<AddonDiagnostic>,
}

struct Session {
    configured_id: String,
    spi_version: u16,
    v3: Option<V3Session>,
    options: Value,
    timeout: Duration,
    child: Child,
    stdin: ChildStdin,
    responses: Receiver<Result<String, String>>,
    manifest: Option<Manifest>,
    preparation: ProviderPreparation,
    prepared: bool,
    score_batches: u64,
    returned_signals: u64,
    accepted_signals: u64,
    log_events_v1: Vec<Value>,
    incomplete_edge_context: bool,
    disabled: bool,
}

struct V3Session {
    prepare: V3GuidanceRequest,
    reports: Vec<V3NegotiationReport>,
    max_candidates_per_score: Option<usize>,
}

#[derive(Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ReaderExit {
    NotStarted,
    Reaped,
    Unconfirmed,
}

#[derive(Debug, Serialize)]
pub(crate) struct ReaderLifecycle {
    provider_id: String,
    state: ReaderExit,
}

#[derive(Debug)]
struct StartFailure {
    state: ReaderExit,
    message: String,
}

impl StartFailure {
    fn before_spawn(message: impl Into<String>) -> Self {
        Self {
            state: ReaderExit::NotStarted,
            message: message.into(),
        }
    }
}

impl Session {
    #[cfg(test)]
    fn start(config: &GuidanceAddonConfig) -> Result<Self, String> {
        Self::start_with_environment(config, None).map_err(|error| error.message)
    }

    fn start_with_environment(
        config: &GuidanceAddonConfig,
        environments: Option<&ProviderEnvironments>,
    ) -> Result<Self, StartFailure> {
        if config.resources_v3.is_some()
            && (config.spi_version != V3_SPI_VERSION || !config.resources.is_empty())
        {
            return Err(StartFailure::before_spawn(
                "v3 resources require a v3 session and cannot be mixed with legacy resources",
            ));
        }
        if !matches!(config.spi_version, SPI_VERSION | V3_SPI_VERSION) {
            return Err(StartFailure::before_spawn(format!(
                "unsupported guidance SPI version {}",
                config.spi_version
            )));
        }
        let mut command = Command::new(&config.program);
        command.args(&config.args).env_remove(PROVIDER_ENV_KEY);
        if let Some(environments) = environments {
            for key in environments.values().flat_map(|values| values.keys()) {
                command.env_remove(key);
            }
            if let Some(environment) = environments.get(&config.id) {
                command.envs(environment);
            }
        }
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|error| {
                StartFailure::before_spawn(format!("cannot start '{}': {error}", config.program))
            })?;
        // After spawn, even a setup error requires explicit reader termination.
        let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
            let _ = child.kill();
            return Err(StartFailure {
                state: if matches!(child.try_wait(), Ok(Some(_))) {
                    ReaderExit::Reaped
                } else {
                    ReaderExit::Unconfirmed
                },
                message: "guidance addon stdio was not piped".to_owned(),
            });
        };
        let (sender, responses) = mpsc::channel();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) => break,
                    Ok(_) => {
                        if sender.send(Ok(line.trim_end().to_owned())).is_err() {
                            break;
                        }
                    }
                    Err(error) => {
                        let _ = sender.send(Err(error.to_string()));
                        break;
                    }
                }
            }
        });
        Ok(Self {
            configured_id: config.id.clone(),
            spi_version: config.spi_version,
            v3: None,
            options: config.options.clone(),
            preparation: ProviderPreparation {
                artifacts: config.artifacts.clone(),
                resources: config.resources.clone(),
                resources_v3: config.resources_v3.clone(),
                anchors: Vec::new(),
            },
            timeout: config
                .timeout_ms
                .map(Duration::from_millis)
                .unwrap_or(DEFAULT_TIMEOUT),
            child,
            stdin,
            responses,
            manifest: None,
            prepared: false,
            score_batches: 0,
            returned_signals: 0,
            accepted_signals: 0,
            log_events_v1: Vec::new(),
            incomplete_edge_context: false,
            disabled: false,
        })
    }

    fn request(&mut self, request: &GuidanceRequest) -> Result<GuidanceResponse, String> {
        let response = self.request_raw(request)?;
        serde_json::from_str(&response).map_err(|error| {
            self.disable();
            format!("cannot decode guidance addon response: {error}")
        })
    }

    fn request_raw(&mut self, request: &impl Serialize) -> Result<String, String> {
        if self.disabled {
            return Err("guidance addon session is disabled after an earlier failure".to_owned());
        }
        let line = serde_json::to_string(request)
            .map_err(|error| format!("cannot encode guidance request: {error}"))?;
        if let Err(error) = writeln!(self.stdin, "{line}").and_then(|_| self.stdin.flush()) {
            self.disable();
            return Err(format!("cannot write guidance request: {error}"));
        }
        let response = match self.responses.recv_timeout(self.timeout) {
            Ok(Ok(response)) => response,
            Ok(Err(error)) => {
                self.disable();
                return Err(error);
            }
            Err(error) => {
                self.disable();
                return Err(format!("guidance addon response timeout: {error}"));
            }
        };
        Ok(response)
    }

    fn disable(&mut self) {
        self.disabled = true;
        let _ = self.child.kill();
    }

    fn close(&mut self) -> ReaderExit {
        if !self.disabled {
            if self.spi_version == V3_SPI_VERSION {
                let _ = self.request_raw(&V3GuidanceRequest::Close {
                    spi_version: V3_SPI_VERSION,
                });
            } else {
                let _ = self.request(&GuidanceRequest::Close {
                    spi_version: SPI_VERSION,
                });
            }
        }
        // A close response is not proof that the reader has exited. Allow a
        // bounded grace period before terminating it, then reap it.
        let deadline = Instant::now() + self.timeout;
        while !self.disabled {
            match self.child.try_wait() {
                Ok(Some(_)) => {
                    self.disabled = true;
                    return ReaderExit::Reaped;
                }
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                _ => break,
            }
        }
        self.disabled = true;
        match self.child.try_wait() {
            Ok(Some(_)) => ReaderExit::Reaped,
            Ok(None) => {
                if self.child.kill().is_ok() {
                    match self.child.wait() {
                        Ok(_) => ReaderExit::Reaped,
                        Err(_) => ReaderExit::Unconfirmed,
                    }
                } else {
                    // A concurrent exit can make kill fail. Never block on an
                    // unconfirmed process: its resources must remain leased.
                    match self.child.try_wait() {
                        Ok(Some(_)) => ReaderExit::Reaped,
                        _ => ReaderExit::Unconfirmed,
                    }
                }
            }
            Err(_) => {
                if self.child.kill().is_ok() {
                    match self.child.wait() {
                        Ok(_) => ReaderExit::Reaped,
                        Err(_) => ReaderExit::Unconfirmed,
                    }
                } else {
                    ReaderExit::Unconfirmed
                }
            }
        }
    }

    fn describe(&mut self) -> Result<Manifest, String> {
        let response = self.request(&GuidanceRequest::Describe {
            spi_version: SPI_VERSION,
            protocol: None,
            supported_scopes: None,
            supported_host_policies: None,
            preparation_capabilities: None,
        })?;
        let GuidanceResponse::Manifest(manifest) = response else {
            return Err("guidance addon did not return a manifest".to_owned());
        };
        if manifest.spi_version != SPI_VERSION {
            return Err(format!(
                "guidance addon reports unsupported SPI version {}",
                manifest.spi_version
            ));
        }
        if manifest.protocol != PROTOCOL_NAME {
            return Err(format!(
                "guidance addon reports unsupported protocol '{}'",
                manifest.protocol
            ));
        }
        self.manifest = Some(manifest.clone());
        Ok(manifest)
    }

    fn prepare_v3(
        &mut self,
        job_id: &str,
        anchors: Vec<Anchor>,
        policy: &[GuidancePolicyEntry],
    ) -> Result<(), String> {
        use bliss_playlist_guidance_spi::{
            V3Anchor, V3Candidate, V3ChannelSelection, V3ResourceConsistency, V3ResourceDescriptor,
        };
        let describe = V3GuidanceRequest::Describe {
            spi_version: V3_SPI_VERSION,
            protocol: V3_PROTOCOL_NAME.into(),
            supported_scopes: vec!["global".into(), "edge".into()],
            supported_host_policies: vec!["bounded_influence".into(), "target_share".into()],
            preparation_capabilities: vec!["bounded_score_batches_v1".into()],
            aggregation_capabilities: vec!["bounded_signal_families_v1".into()],
        };
        let line = self.request_raw(&describe)?;
        let manifest = bliss_playlist_guidance_spi::decode_v3_manifest(&line, &self.configured_id)
            .map_err(|error| format!("invalid v3 provider manifest: {error}"))?;
        let selections = policy
            .iter()
            .filter(|entry| entry.provider_id == self.configured_id)
            .map(|entry| V3ChannelSelection {
                channel: entry.channel.clone(),
                policy: entry.policy_kind(),
                weight: entry.bounded_weight(),
                target_percent: entry.target_percent,
            })
            .collect();
        let prepare = V3GuidanceRequest::Prepare {
            spi_version: V3_SPI_VERSION,
            job_id: job_id.into(),
            options: self.options.clone(),
            artifacts: self.preparation.artifacts.clone(),
            resources: self.preparation.resources_v3.clone().unwrap_or_else(|| {
                self.preparation
                    .resources
                    .iter()
                    .map(|resource| V3ResourceDescriptor {
                        kind: resource.kind.clone(),
                        path: resource.path.clone(),
                        access: resource.access.clone(),
                        consistency: V3ResourceConsistency::Live,
                    })
                    .collect()
            }),
            anchors: anchors
                .into_iter()
                .map(|anchor| V3Anchor {
                    anchor_id: anchor.anchor_id,
                    track: V3Candidate {
                        candidate: anchor.track,
                        identities: vec![],
                    },
                })
                .collect(),
            selected_channels: selections,
        };
        let serialized = serde_json::to_string(&prepare).map_err(|error| error.to_string())?;
        bliss_playlist_guidance_spi::decode_v3_request(&serialized)
            .map_err(|error| format!("invalid v3 preparation: {error}"))?;
        let reports = [GuidanceScope::Global, GuidanceScope::Edge]
            .into_iter()
            .map(|scope| {
                bliss_playlist_guidance_spi::negotiate_v3_report(
                    &self.configured_id,
                    &describe,
                    &manifest,
                    &prepare,
                    scope,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let references: Vec<_> = reports.iter().collect();
        let prepare = bliss_playlist_guidance_spi::filter_v3_prepare(&prepare, &references)
            .map_err(str::to_owned)?;
        let line = self.request_raw(&prepare)?;
        let response: GuidanceResponse = serde_json::from_str(&line)
            .map_err(|error| format!("invalid v3 prepare response: {error}"))?;
        match response {
            GuidanceResponse::Prepared {
                provider_id,
                diagnostics,
                ..
            } if provider_id == self.configured_id => {
                retain_log_events(&mut self.log_events_v1, &diagnostics);
                self.v3 = Some(V3Session {
                    prepare,
                    reports,
                    max_candidates_per_score: manifest
                        .max_candidates_per_score
                        .map(|limit| limit.get() as usize),
                });
                self.prepared = true;
                Ok(())
            }
            GuidanceResponse::Error { message, .. } => Err(message),
            _ => Err("v3 provider did not return matching prepared response".into()),
        }
    }

    fn prepare(&mut self, job_id: &str, anchors: Vec<Anchor>) -> Result<(), String> {
        let mut preparation = self.preparation.clone();
        preparation.anchors = anchors;
        let response = self.request(&GuidanceRequest::Prepare {
            spi_version: SPI_VERSION,
            job_id: job_id.to_owned(),
            options: self.options.clone(),
            artifacts: preparation.artifacts,
            resources: preparation.resources,
            anchors: preparation.anchors,
        })?;
        match response {
            GuidanceResponse::Prepared { diagnostics, .. } => {
                retain_log_events(&mut self.log_events_v1, &diagnostics);
                self.prepared = true;
                Ok(())
            }
            GuidanceResponse::Error { message, .. } => Err(message),
            other => Err(format!(
                "guidance addon returned unexpected response {other:?}"
            )),
        }
    }

    #[allow(dead_code)] // Activated by the shared planner boundary in Task 5.
    fn score(
        &mut self,
        request_id: &str,
        context: ScoreContext,
        candidates: Vec<Candidate>,
    ) -> Result<Vec<ProviderSignal>, String> {
        if self.spi_version == V3_SPI_VERSION {
            return self.score_v3(request_id, context, candidates);
        }
        let candidate_ids = candidates
            .iter()
            .map(|candidate| candidate.candidate_id.clone())
            .collect::<BTreeSet<_>>();
        let response = self.request(&GuidanceRequest::Score {
            spi_version: SPI_VERSION,
            request_id: request_id.to_owned(),
            context,
            candidates,
        })?;
        match response {
            GuidanceResponse::Scores {
                signals,
                diagnostics,
                ..
            } => {
                retain_log_events(&mut self.log_events_v1, &diagnostics);
                let accepted = validate_batch_signals(&candidate_ids, signals)?;
                let manifest = self.manifest.as_ref().ok_or_else(|| {
                    "guidance addon was scored before manifest negotiation".to_owned()
                })?;
                validate_manifest_signals(manifest, &accepted.1)?;
                self.score_batches += 1;
                self.returned_signals += accepted.0;
                self.accepted_signals += accepted.1.len() as u64;
                Ok(accepted
                    .1
                    .into_iter()
                    .map(|signal| ProviderSignal {
                        provider_id: manifest.provider_id.clone(),
                        signal,
                        explanations: Vec::new(),
                    })
                    .collect())
            }
            GuidanceResponse::Error { message, .. } => Err(message),
            other => Err(format!(
                "guidance addon returned unexpected response {other:?}"
            )),
        }
    }

    fn score_v3(
        &mut self,
        request_id: &str,
        context: ScoreContext,
        candidates: Vec<Candidate>,
    ) -> Result<Vec<ProviderSignal>, String> {
        use bliss_playlist_guidance_spi::V3Candidate;
        let state = self.v3.as_ref().ok_or("v3 provider is not prepared")?;
        if !state
            .reports
            .iter()
            .any(|report| report.scope == context.scope)
        {
            return Err("v3 score scope was not negotiated".into());
        }
        let prepare = state.prepare.clone();
        let V3GuidanceRequest::Prepare {
            selected_channels, ..
        } = &prepare
        else {
            return Err("invalid v3 preparation".into());
        };
        let selected = selected_channels
            .iter()
            .map(|entry| entry.channel.clone())
            .collect();
        // A newly selected bridge was not among the frozen prepare anchors.
        // Never invent an edge or send a context the provider must reject.
        // Use the independently negotiated global scope when available.
        let incomplete_edge = context.scope == GuidanceScope::Edge
            && bliss_playlist_guidance_spi::validate_v3_score_context(
                &prepare,
                &V3GuidanceRequest::Score {
                    spi_version: V3_SPI_VERSION,
                    request_id: request_id.to_owned(),
                    context: context.clone(),
                    candidates: Vec::new(),
                },
            )
            .is_err();
        if incomplete_edge
            && v3_score_batches(&state.reports, &GuidanceScope::Edge, &selected)
                .iter()
                .any(|(scope, _)| *scope == GuidanceScope::Edge)
        {
            self.incomplete_edge_context = true;
        }
        let scope = if incomplete_edge {
            GuidanceScope::Global
        } else {
            context.scope.clone()
        };
        let batches = v3_score_batches(&state.reports, &scope, &selected);
        let reports = state.reports.clone();
        let limit = state
            .max_candidates_per_score
            .unwrap_or(candidates.len().max(1));
        let mut candidate_ids = BTreeSet::new();
        if candidates
            .iter()
            .any(|candidate| !candidate_ids.insert(&candidate.candidate_id))
        {
            return Err("duplicate candidate identity across score batches".into());
        }
        let chunks: Vec<&[Candidate]> = if candidates.is_empty() {
            vec![&[]]
        } else {
            candidates.chunks(limit).collect()
        };
        let mut combined = Vec::new();
        for (index, (scope, accepted_channels)) in batches.into_iter().enumerate() {
            let report = reports
                .iter()
                .find(|report| report.scope == scope)
                .ok_or("v3 score scope was not negotiated")?;
            let mut batch_context = context.clone();
            batch_context.scope = scope;
            if batch_context.scope == GuidanceScope::Global {
                batch_context.left_anchor_id = None;
                batch_context.right_anchor_id = None;
                if let V3GuidanceRequest::Prepare { anchors, .. } = &prepare {
                    batch_context
                        .context_track_ids
                        .retain(|id| anchors.iter().any(|anchor| anchor.anchor_id == *id));
                }
            }
            for (chunk_index, chunk) in chunks.iter().enumerate() {
                let base_id = if index == 0 {
                    request_id.to_owned()
                } else {
                    format!("{request_id}-global")
                };
                let score = V3GuidanceRequest::Score {
                    spi_version: V3_SPI_VERSION,
                    request_id: if chunk_index == 0 {
                        base_id.clone()
                    } else {
                        format!("{base_id}-batch-{}", chunk_index + 1)
                    },
                    context: batch_context.clone(),
                    candidates: chunk
                        .iter()
                        .cloned()
                        .map(|candidate| V3Candidate {
                            candidate,
                            identities: vec![],
                        })
                        .collect(),
                };
                let encoded = serde_json::to_string(&score).map_err(|error| error.to_string())?;
                bliss_playlist_guidance_spi::decode_v3_request(&encoded)
                    .map_err(|error| format!("invalid v3 score request: {error}"))?;
                let line = self.request_raw(&score)?;
                if serde_json::from_str::<Value>(&line)
                    .ok()
                    .and_then(|value| value.get("type").and_then(Value::as_str).map(str::to_owned))
                    .as_deref()
                    == Some("error")
                {
                    return match serde_json::from_str::<GuidanceResponse>(&line) {
                        Ok(GuidanceResponse::Error {
                            provider_id,
                            code,
                            message,
                            ..
                        }) if provider_id
                            .as_deref()
                            .is_none_or(|id| id == self.configured_id) =>
                        {
                            Err(format!("provider error {code}: {message}"))
                        }
                        _ => Err("invalid v3 provider error response".into()),
                    };
                }
                let response = bliss_playlist_guidance_spi::decode_v3_scores(&line)
                    .map_err(|error| format!("invalid v3 score response: {error}"))?;
                bliss_playlist_guidance_spi::validate_v3_score_exchange(
                    &prepare, &score, &response, report,
                )
                .map_err(str::to_owned)?;
                retain_log_events(&mut self.log_events_v1, &response.diagnostics);
                self.score_batches += 1;
                self.returned_signals += response.signals.len() as u64;
                let accepted: Vec<_> = response
                    .signals
                    .into_iter()
                    .filter(|signal| accepted_channels.contains(&signal.signal.channel))
                    .map(|signal| ProviderSignal {
                        provider_id: self.configured_id.clone(),
                        signal: signal.signal,
                        explanations: signal.explanations,
                    })
                    .collect();
                self.accepted_signals += accepted.len() as u64;
                combined.extend(accepted);
            }
        }
        Ok(combined)
    }
}

fn v3_score_batches(
    reports: &[V3NegotiationReport],
    requested_scope: &GuidanceScope,
    selected: &BTreeSet<String>,
) -> Vec<(GuidanceScope, BTreeSet<String>)> {
    use bliss_playlist_guidance_spi::negotiation::ChannelStatus;
    let active = |scope: &GuidanceScope| -> BTreeSet<String> {
        reports
            .iter()
            .find(|report| &report.scope == scope)
            .into_iter()
            .flat_map(|report| report.channels.iter())
            .filter(|(channel, diagnostic)| {
                selected.contains(*channel) && diagnostic.status == ChannelStatus::Active
            })
            .map(|(channel, _)| channel.clone())
            .collect()
    };
    let primary = active(requested_scope);
    let mut result = Vec::new();
    if !primary.is_empty() {
        result.push((requested_scope.clone(), primary.clone()));
    }
    if *requested_scope == GuidanceScope::Edge {
        let global = active(&GuidanceScope::Global)
            .difference(&primary)
            .cloned()
            .collect::<BTreeSet<_>>();
        if !global.is_empty() {
            result.push((GuidanceScope::Global, global));
        }
    }
    result
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

/// A best-effort collection of optional guidance addon sessions.
pub(crate) struct GuidanceHost {
    sessions: Vec<Session>,
    pub diagnostics: Vec<AddonDiagnostic>,
    conflicting_targets: BTreeSet<(String, String)>,
    unique_reader_ids: BTreeSet<String>,
    startup_outcomes: Vec<ReaderLifecycle>,
}

fn conflicting_target_channels<'a>(
    reports: impl IntoIterator<Item = &'a V3NegotiationReport>,
) -> BTreeSet<(String, String)> {
    use bliss_playlist_guidance_spi::negotiation::ChannelStatus;
    use bliss_playlist_guidance_spi::policy::HostPolicyKind;
    let active: BTreeSet<_> = reports
        .into_iter()
        .flat_map(|report| {
            report
                .selected_channels
                .iter()
                .filter_map(move |(channel, selection)| {
                    let diagnostic = report.channels.get(channel)?;
                    (diagnostic.status == ChannelStatus::Active
                        && matches!(selection.policy, HostPolicyKind::TargetShare)
                        && selection.target_percent.unwrap_or(0) > 0)
                        .then(|| (report.provider_id.clone(), channel.clone()))
                })
        })
        .collect();
    if active.len() > 1 {
        active
    } else {
        BTreeSet::new()
    }
}

impl GuidanceHost {
    /// Proof for successful result artifacts only. Missing output is never proof
    /// that a reader exited, for example if the optimizer itself is killed.
    pub(crate) fn finish_readers(&mut self) -> Vec<ReaderLifecycle> {
        let unique_reader_ids = &self.unique_reader_ids;
        self.sessions
            .iter_mut()
            .filter(|session| {
                session.spi_version == V3_SPI_VERSION
                    && unique_reader_ids.contains(&session.configured_id)
            })
            .map(|session| ReaderLifecycle {
                provider_id: session.configured_id.clone(),
                state: session.close(),
            })
            .chain(self.startup_outcomes.drain(..))
            .collect()
    }

    pub(crate) fn start(configs: &[GuidanceAddonConfig]) -> Self {
        let mut counts = BTreeMap::<&str, usize>::new();
        for config in configs {
            *counts.entry(&config.id).or_default() += 1;
        }
        let mut host = Self {
            sessions: Vec::new(),
            startup_outcomes: Vec::new(),
            diagnostics: Vec::new(),
            conflicting_targets: BTreeSet::new(),
            unique_reader_ids: counts
                .into_iter()
                .filter(|(_, count)| *count == 1)
                .map(|(id, _)| id.to_owned())
                .collect(),
        };
        let environments = provider_environments();
        for config in configs {
            let result = match &environments {
                Ok(values) => Session::start_with_environment(config, values.as_ref()),
                Err(message) => Err(StartFailure::before_spawn(*message)),
            };
            match result {
                Ok(session) => host.sessions.push(session),
                Err(error) => {
                    if config.spi_version == V3_SPI_VERSION
                        && host.unique_reader_ids.contains(&config.id)
                    {
                        host.startup_outcomes.push(ReaderLifecycle {
                            provider_id: config.id.clone(),
                            state: error.state,
                        });
                    }
                    host.diagnostics.push(AddonDiagnostic {
                        configured_id: config.id.clone(),
                        provider_id: None,
                        state: "failed",
                        message: Some(error.message),
                        prepared: false,
                        score_batches: 0,
                        returned_signals: 0,
                        accepted_signals: 0,
                        log_events_v1: Vec::new(),
                    });
                }
            }
        }
        host
    }

    pub(crate) fn prepare(
        &mut self,
        job_id: &str,
        anchors: Vec<Anchor>,
        policy: &[GuidancePolicyEntry],
    ) {
        for session in &mut self.sessions {
            if session.disabled {
                continue;
            }
            if session.spi_version == V3_SPI_VERSION {
                match session.prepare_v3(job_id, anchors.clone(), policy) {
                    Ok(()) => self.diagnostics.push(AddonDiagnostic {
                        configured_id: session.configured_id.clone(),
                        provider_id: Some(session.configured_id.clone()),
                        state: "prepared",
                        message: None,
                        prepared: true,
                        score_batches: 0,
                        returned_signals: 0,
                        accepted_signals: 0,
                        log_events_v1: session.log_events_v1.clone(),
                    }),
                    Err(message) => {
                        session.disable();
                        host_failure(&mut self.diagnostics, session, message);
                    }
                }
                continue;
            }
            let manifest = match session.describe() {
                Ok(manifest) => manifest,
                Err(message) => {
                    session.disable();
                    host_failure(&mut self.diagnostics, session, message);
                    continue;
                }
            };
            if manifest.provider_id != session.configured_id {
                session.disable();
                host_failure(
                    &mut self.diagnostics,
                    session,
                    format!(
                        "manifest provider id '{}' does not match configured id '{}'",
                        manifest.provider_id, session.configured_id
                    ),
                );
                continue;
            }
            if let Err(message) = validate_manifest_policy(&manifest, policy) {
                session.disable();
                host_failure(&mut self.diagnostics, session, message);
                continue;
            }
            match session.prepare(job_id, anchors.clone()) {
                Ok(()) => self.diagnostics.push(AddonDiagnostic {
                    configured_id: session.configured_id.clone(),
                    provider_id: Some(manifest.provider_id),
                    state: "prepared",
                    message: None,
                    prepared: session.prepared,
                    score_batches: session.score_batches,
                    returned_signals: session.returned_signals,
                    accepted_signals: session.accepted_signals,
                    log_events_v1: session.log_events_v1.clone(),
                }),
                Err(message) => {
                    session.disable();
                    host_failure(&mut self.diagnostics, session, message);
                }
            }
        }
        self.conflicting_targets = conflicting_target_channels(
            self.sessions
                .iter()
                .filter_map(|session| session.v3.as_ref())
                .flat_map(|state| state.reports.iter()),
        );
        for (provider, channel) in &self.conflicting_targets {
            self.diagnostics.push(AddonDiagnostic {
                configured_id: provider.clone(), provider_id: Some(provider.clone()),
                state: "policy_conflict", message: Some(format!(
                    "Target-share channel '{channel}' was not applied: only one active target-share policy is allowed")),
                prepared: true, score_batches: 0, returned_signals: 0, accepted_signals: 0,
                log_events_v1: Vec::new(),
            });
        }
    }

    pub(crate) fn accepted_signal_count(&self) -> usize {
        self.diagnostics
            .iter()
            .map(|diagnostic| diagnostic.accepted_signals as usize)
            .sum()
    }

    #[allow(dead_code)] // Activated by the shared planner boundary in Task 5.
    pub(crate) fn score(
        &mut self,
        request_id: &str,
        context: ScoreContext,
        candidates: Vec<Candidate>,
        weights: &GuidanceWeights,
        candidate_index: &BTreeMap<String, usize>,
    ) -> GuidanceBatch {
        let mut signals = Vec::new();
        for session in &mut self.sessions {
            if session.disabled {
                continue;
            }
            match session.score(request_id, context.clone(), candidates.clone()) {
                Ok(mut values) => {
                    let before = values.len();
                    values.retain(|entry| {
                        !self
                            .conflicting_targets
                            .contains(&(entry.provider_id.clone(), entry.signal.channel.clone()))
                    });
                    session.accepted_signals = session
                        .accepted_signals
                        .saturating_sub((before - values.len()) as u64);
                    refresh_prepared_diagnostic(
                        &mut self.diagnostics,
                        &session.configured_id,
                        session.score_batches,
                        session.returned_signals,
                        session.accepted_signals,
                        &session.log_events_v1,
                    );
                    if session.incomplete_edge_context {
                        if let Some(diagnostic) = self.diagnostics.iter_mut().rev().find(|item| {
                            item.configured_id == session.configured_id && item.state == "prepared"
                        }) {
                            diagnostic.message = Some("Some transition context was not prepared; only available global guidance was used for those transitions".into());
                        }
                    }
                    signals.append(&mut values);
                }
                Err(message) => {
                    session.disable();
                    host_failure(&mut self.diagnostics, session, message);
                }
            }
        }
        let mut batch = aggregate_batch(signals, weights, candidate_index);
        batch.diagnostics = self.diagnostics.clone();
        batch
    }
}

fn refresh_prepared_diagnostic(
    diagnostics: &mut [AddonDiagnostic],
    configured_id: &str,
    score_batches: u64,
    returned_signals: u64,
    accepted_signals: u64,
    log_events_v1: &[Value],
) {
    if let Some(diagnostic) = diagnostics.iter_mut().rev().find(|diagnostic| {
        diagnostic.configured_id == configured_id && diagnostic.state == "prepared"
    }) {
        diagnostic.score_batches = score_batches;
        diagnostic.returned_signals = returned_signals;
        diagnostic.accepted_signals = accepted_signals;
        diagnostic.log_events_v1 = log_events_v1.to_vec();
    }
}

fn host_failure(diagnostics: &mut Vec<AddonDiagnostic>, session: &Session, message: String) {
    diagnostics.push(AddonDiagnostic {
        configured_id: session.configured_id.clone(),
        provider_id: session
            .manifest
            .as_ref()
            .map(|manifest| manifest.provider_id.clone()),
        state: "failed",
        message: Some(message),
        prepared: session.prepared,
        score_batches: session.score_batches,
        returned_signals: session.returned_signals,
        accepted_signals: session.accepted_signals,
        log_events_v1: session.log_events_v1.clone(),
    });
}

fn retain_log_events(retained: &mut Vec<Value>, diagnostics: &Diagnostics) {
    let Some(events) = diagnostics
        .details
        .as_ref()
        .and_then(|details| details.get(LOG_EVENTS_KEY))
        .and_then(Value::as_array)
    else {
        return;
    };
    for event in events {
        if retained.len() >= MAX_LOG_EVENTS {
            break;
        }
        let valid = event.get("event_version").and_then(Value::as_str) == Some(LOG_EVENT_VERSION)
            && serde_json::to_vec(event)
                .map(|bytes| bytes.len() <= MAX_LOG_EVENT_BYTES)
                .unwrap_or(false);
        if valid {
            retained.push(event.clone());
        }
    }
}

#[allow(dead_code)] // Called by GuidanceHost::score once a planner requests guidance.
fn validate_batch_signals(
    candidate_ids: &BTreeSet<String>,
    signals: Vec<GuidanceSignal>,
) -> Result<(u64, Vec<GuidanceSignal>), String> {
    let returned = signals.len() as u64;
    if let Some(signal) = signals
        .iter()
        .find(|signal| !candidate_ids.contains(&signal.candidate_id))
    {
        return Err(format!(
            "guidance addon returned candidate '{}' outside the score batch",
            signal.candidate_id
        ));
    }
    let mut accepted = signals
        .into_iter()
        .filter(|signal| {
            signal.scope == GuidanceScope::Global || signal.scope == GuidanceScope::Edge
        })
        .map(GuidanceSignal::bounded)
        .collect::<Vec<_>>();
    accepted.sort_by(|left, right| {
        left.candidate_id
            .cmp(&right.candidate_id)
            .then_with(|| left.channel.cmp(&right.channel))
    });
    Ok((returned, accepted))
}

fn validate_manifest_signals(
    manifest: &Manifest,
    signals: &[GuidanceSignal],
) -> Result<(), String> {
    for signal in signals {
        let Some(channel) = manifest
            .channels
            .iter()
            .find(|channel| channel.channel == signal.channel)
        else {
            return Err(format!(
                "guidance addon returned undeclared channel '{}'",
                signal.channel
            ));
        };
        if !channel.scopes.contains(&signal.scope) {
            return Err(format!(
                "guidance addon returned channel '{}' for undeclared scope {:?}",
                signal.channel, signal.scope
            ));
        }
    }
    Ok(())
}

/// Ensures that a host never silently changes the requested policy type for a
/// provider-local channel. Unsupported optional guidance is neutralized by
/// disabling only that provider session during preparation.
fn validate_manifest_policy(
    manifest: &Manifest,
    policy: &[GuidancePolicyEntry],
) -> Result<(), String> {
    for entry in policy
        .iter()
        .filter(|entry| entry.provider_id == manifest.provider_id)
        .filter(|entry| entry.bounded_weight() != 0.0 || entry.target_percent.unwrap_or(0) > 0)
    {
        let channel = manifest
            .channels
            .iter()
            .find(|channel| channel.channel == entry.channel)
            .ok_or_else(|| {
                format!(
                    "guidance provider '{}' does not declare channel '{}'",
                    manifest.provider_id, entry.channel
                )
            })?;
        let requested = entry.policy_kind();
        if !channel.supported_host_policies.contains(&requested) {
            return Err(format!(
                "guidance provider '{}' channel '{}' does not support host policy {:?}",
                manifest.provider_id, entry.channel, requested
            ));
        }
    }
    Ok(())
}

#[allow(dead_code)] // Called by GuidanceHost::score at the planner boundary.
fn aggregate_batch(
    mut signals: Vec<ProviderSignal>,
    weights: &GuidanceWeights,
    candidate_index: &BTreeMap<String, usize>,
) -> GuidanceBatch {
    signals.sort_by(|left, right| {
        left.provider_id
            .cmp(&right.provider_id)
            .then_with(|| left.signal.candidate_id.cmp(&right.signal.candidate_id))
            .then_with(|| left.signal.channel.cmp(&right.signal.channel))
    });
    let observed = signals.len() as u64;
    let mut family_weights = BTreeMap::<(String, String, String), f64>::new();
    for item in &signals {
        if item.signal.confidence <= 0.0 {
            continue;
        }
        if weights
            .target_by_provider_channel
            .contains_key(&(item.provider_id.clone(), item.signal.channel.clone()))
        {
            continue;
        }
        if let Some(family) = signal_family(&item.signal) {
            let key = (
                item.provider_id.clone(),
                item.signal.candidate_id.clone(),
                family.to_owned(),
            );
            *family_weights.entry(key).or_default() += weights
                .weight(&item.provider_id, &item.signal.channel)
                .abs();
        }
    }
    let mut adjustment_by_candidate = BTreeMap::<usize, f64>::new();
    let mut applied = 0_u64;
    let mut contributions_by_candidate = BTreeMap::<usize, Vec<AppliedGuidanceContribution>>::new();
    for provider_signal in signals {
        let ProviderSignal {
            provider_id,
            signal,
            explanations,
        } = provider_signal;
        let Some(candidate) = candidate_index.get(&signal.candidate_id).copied() else {
            continue;
        };
        let policy_weight = weights.weight(&provider_id, &signal.channel);
        let is_target = weights
            .target_by_provider_channel
            .contains_key(&(provider_id.clone(), signal.channel.clone()));
        let denominator = (!is_target)
            .then(|| signal_family(&signal))
            .flatten()
            .and_then(|family| {
                family_weights.get(&(
                    provider_id.clone(),
                    signal.candidate_id.clone(),
                    family.to_owned(),
                ))
            })
            .copied()
            .unwrap_or(1.0)
            .max(1.0);
        let contribution = policy_weight * signal.score * signal.confidence / denominator;
        if contribution != 0.0 {
            applied += 1;
            *adjustment_by_candidate.entry(candidate).or_default() += contribution;
            contributions_by_candidate
                .entry(candidate)
                .or_default()
                .push(AppliedGuidanceContribution {
                    provider_id,
                    channel: signal.channel,
                    scope: signal.scope,
                    signal_score: signal.score,
                    confidence: signal.confidence,
                    policy_weight,
                    contribution,
                    rationale: signal.rationale,
                    explanations,
                });
        }
    }
    for adjustment in adjustment_by_candidate.values_mut() {
        *adjustment = adjustment.clamp(-GUIDANCE_CAP, GUIDANCE_CAP);
    }
    GuidanceBatch {
        adjustment_by_candidate,
        contributions_by_candidate,
        observed,
        applied,
        diagnostics: Vec::new(),
    }
}

fn signal_family(signal: &GuidanceSignal) -> Option<&str> {
    signal
        .observation
        .as_ref()?
        .get("guidance_family_v1")?
        .as_str()
        .filter(|family| {
            !family.is_empty()
                && family.len() <= 64
                && family
                    .bytes()
                    .all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == b'_')
        })
}

#[cfg(test)]
mod tests {
    fn context_test_host() -> super::GuidanceHost {
        use super::*;
        let provider = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/synthetic/guidance-v3-context-provider.py");
        let config: GuidanceAddonConfig = serde_json::from_value(serde_json::json!({
            "id":"context-provider", "program":"python", "args":[provider], "spi_version":3,
            "options":{}, "artifacts":[], "resources":[], "timeout_ms":5000
        }))
        .unwrap();
        let policy = [GuidancePolicyEntry {
            provider_id: "context-provider".into(),
            channel: "similarity".into(),
            weight: 0.5,
            target_percent: None,
        }];
        let anchor: Anchor = serde_json::from_value(
            serde_json::json!({"anchor_id":"original", "candidate_id":"original"}),
        )
        .unwrap();
        let mut host = GuidanceHost::start(&[config]);
        host.prepare("job", vec![anchor], &policy);
        assert_eq!(host.diagnostics[0].state, "prepared");
        host
    }

    #[test]
    fn v3_dynamic_gap_uses_global_guidance_and_keeps_session_for_later_edges() {
        use super::*;
        let mut host = context_test_host();
        let candidate: Candidate =
            serde_json::from_value(serde_json::json!({"candidate_id":"candidate"})).unwrap();
        let weights = GuidanceWeights::from_policy(&[GuidancePolicyEntry {
            provider_id: "context-provider".into(),
            channel: "similarity".into(),
            weight: 0.5,
            target_percent: None,
        }]);
        let index = BTreeMap::from([("candidate".to_owned(), 0)]);
        let ctx = |right: &str| ScoreContext {
            scope: GuidanceScope::Edge,
            left_anchor_id: Some("original".into()),
            right_anchor_id: Some(right.into()),
            context_track_ids: vec!["original".into(), right.into()],
        };
        let gap = host.score(
            "dynamic",
            ctx("bliss-row-99"),
            vec![candidate.clone()],
            &weights,
            &index,
        );
        assert_eq!(gap.applied, 1);
        assert_eq!(
            gap.contributions_by_candidate[&0][0].scope,
            GuidanceScope::Global
        );
        assert_eq!(host.diagnostics[0].state, "prepared");
        assert!(host.diagnostics[0]
            .message
            .as_deref()
            .unwrap_or("")
            .contains("context"));
        let next = host.score("later", ctx("original"), vec![candidate], &weights, &index);
        assert_eq!(next.applied, 1);
        assert_eq!(
            next.contributions_by_candidate[&0][0].scope,
            GuidanceScope::Edge
        );
    }

    #[test]
    fn v3_dynamic_gap_without_global_capability_is_neutral_and_keeps_session() {
        use super::*;
        let provider = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/synthetic/guidance-v3-context-provider.py");
        let config: GuidanceAddonConfig = serde_json::from_value(serde_json::json!({
            "id":"context-provider", "program":"python", "args":[provider,"edge-only"], "spi_version":3,
            "options":{}, "artifacts":[], "resources":[], "timeout_ms":5000
        })).unwrap();
        let policy = [GuidancePolicyEntry {
            provider_id: "context-provider".into(),
            channel: "similarity".into(),
            weight: 0.5,
            target_percent: None,
        }];
        let anchor: Anchor = serde_json::from_value(
            serde_json::json!({"anchor_id":"original", "candidate_id":"original"}),
        )
        .unwrap();
        let mut host = GuidanceHost::start(&[config]);
        host.prepare("job", vec![anchor], &policy);
        let candidate: Candidate =
            serde_json::from_value(serde_json::json!({"candidate_id":"candidate"})).unwrap();
        let weights = GuidanceWeights::from_policy(&policy);
        let index = BTreeMap::from([("candidate".to_owned(), 0)]);
        let ctx = |right: &str| ScoreContext {
            scope: GuidanceScope::Edge,
            left_anchor_id: Some("original".into()),
            right_anchor_id: Some(right.into()),
            context_track_ids: vec!["original".into(), right.into()],
        };
        let gap = host.score(
            "dynamic",
            ctx("bliss-row-99"),
            vec![candidate.clone()],
            &weights,
            &index,
        );
        assert_eq!(gap.applied, 0);
        assert_eq!(host.diagnostics[0].state, "prepared");
        let next = host.score("later", ctx("original"), vec![candidate], &weights, &index);
        assert_eq!(next.applied, 1);
    }

    #[test]
    fn v3_provider_error_is_reported_as_protocol_error_not_score_json_error() {
        use super::*;
        let mut host = context_test_host();
        let candidate: Candidate =
            serde_json::from_value(serde_json::json!({"candidate_id":"candidate"})).unwrap();
        let ctx = ScoreContext {
            scope: GuidanceScope::Edge,
            left_anchor_id: Some("original".into()),
            right_anchor_id: Some("original".into()),
            context_track_ids: vec![],
        };
        let weights = GuidanceWeights::default();
        host.score(
            "provider-error",
            ctx,
            vec![candidate],
            &weights,
            &BTreeMap::new(),
        );
        let failure = host
            .diagnostics
            .iter()
            .find(|item| item.state == "failed")
            .unwrap();
        let message = failure.message.as_deref().unwrap();
        assert!(message.contains("TEST_FAILURE"), "{message}");
        assert!(message.contains("specific provider failure"), "{message}");
    }
    #[test]
    fn missing_provider_proves_no_start_only_for_unique_v3_readers() {
        use super::*;
        let addon = |id: &str, version: u32| -> GuidanceAddonConfig {
            serde_json::from_value(serde_json::json!({
                "id":id, "program":"./this-provider-does-not-exist", "spi_version":version
            }))
            .unwrap()
        };
        let mut host = GuidanceHost::start(&[
            addon("one", 3),
            addon("two", 2),
            addon("three", 3),
            addon("three", 3),
        ]);
        assert_eq!(host.diagnostics.len(), 4);
        assert_eq!(
            serde_json::to_value(host.finish_readers()).unwrap(),
            serde_json::json!([{"provider_id":"one","state":"not_started"}])
        );
    }

    #[test]
    fn malformed_private_environment_never_starts_a_provider_or_reports_secrets() {
        use super::*;
        let marker = "BLISS_TEST_MALFORMED_ENV_CHILD";
        if std::env::var_os(marker).is_some() {
            let config: GuidanceAddonConfig = serde_json::from_value(serde_json::json!({
                "id":"first", "program":"python", "spi_version":3,
                "args":["-c", "raise RuntimeError('provider must not start')"]
            }))
            .unwrap();
            let mut host = GuidanceHost::start(std::slice::from_ref(&config));
            assert!(host.sessions.is_empty());
            assert_eq!(host.diagnostics.len(), 1);
            assert!(!format!("{:?}", host.diagnostics).contains("fake-secret"));
            assert_eq!(
                serde_json::to_value(host.finish_readers()).unwrap(),
                serde_json::json!([{"provider_id":"first","state":"not_started"}])
            );
            assert!(GuidanceHost::start(&[config.clone(), config])
                .finish_readers()
                .is_empty());
            return;
        }
        let result = Command::new(std::env::current_exe().unwrap())
            .args(["--nocapture", "--exact", "guidance::tests::malformed_private_environment_never_starts_a_provider_or_reports_secrets"])
            .env(marker, "1")
            .env("BLISS_GUIDANCE_PROVIDER_ENV_V1", "{fake-secret")
            .output().unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert!(!String::from_utf8_lossy(&result.stdout).contains("fake-secret"));
        assert!(!String::from_utf8_lossy(&result.stderr).contains("fake-secret"));
    }
    #[test]
    fn provider_private_environments_do_not_leak_to_siblings() {
        use super::*;
        let marker = "BLISS_TEST_PRIVATE_ENV_CHILD";
        if let Some(directory) = std::env::var_os(marker) {
            let script = "import json,os,sys; open(sys.argv[1],'w').write(json.dumps({k:os.environ.get(k) for k in ['PRIVATE_A','PRIVATE_B','SHARED_KEY','BLISS_GUIDANCE_PROVIDER_ENV_V1']})); sys.stdin.readline(); print('{}',flush=True)";
            let configs: Vec<GuidanceAddonConfig> = serde_json::from_value(serde_json::json!([
                {"id":"first", "program":"python", "spi_version":3, "timeout_ms":2000,
                 "args":["-c",script,std::path::Path::new(&directory).join("first.json")]},
                {"id":"second", "program":"python", "spi_version":3, "timeout_ms":2000,
                 "args":["-c",script,std::path::Path::new(&directory).join("second.json")]}
            ]))
            .unwrap();
            let mut host = GuidanceHost::start(&configs);
            assert_eq!(host.sessions.len(), 2);
            assert!(host
                .sessions
                .iter_mut()
                .all(|session| session.close() == ReaderExit::Reaped));
            return;
        }
        let directory = std::env::temp_dir().join(
            format!(
                "guidance-env-{}-{:?}",
                std::process::id(),
                std::thread::current().id()
            )
            .replace(['(', ')'], ""),
        );
        std::fs::create_dir(&directory).unwrap();
        let result = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "guidance::tests::provider_private_environments_do_not_leak_to_siblings",
            ])
            .env(marker, &directory)
            .env(
                "BLISS_GUIDANCE_PROVIDER_ENV_V1",
                r#"{"first":{"PRIVATE_A":"first-secret","SHARED_KEY":"first"},"second":{"PRIVATE_B":"second-secret","SHARED_KEY":"second"}}"#,
            )
            .env("PRIVATE_A", "ambient-a")
            .env("PRIVATE_B", "ambient-b")
            .status()
            .unwrap();
        assert!(result.success());
        let first: Value =
            serde_json::from_slice(&std::fs::read(directory.join("first.json")).unwrap()).unwrap();
        let second: Value =
            serde_json::from_slice(&std::fs::read(directory.join("second.json")).unwrap()).unwrap();
        assert_eq!(
            first,
            serde_json::json!({"PRIVATE_A":"first-secret","PRIVATE_B":null,"SHARED_KEY":"first","BLISS_GUIDANCE_PROVIDER_ENV_V1":null})
        );
        assert_eq!(
            second,
            serde_json::json!({"PRIVATE_A":null,"PRIVATE_B":"second-secret","SHARED_KEY":"second","BLISS_GUIDANCE_PROVIDER_ENV_V1":null})
        );
        std::fs::remove_dir_all(directory).unwrap();
    }
    #[test]
    fn close_allows_provider_to_finish_after_its_close_response() {
        use super::*;
        let marker = std::env::temp_dir().join(
            format!(
                "optimizer-provider-close-{}-{:?}",
                std::process::id(),
                std::thread::current().id()
            )
            .replace(['(', ')'], ""),
        );
        let config: GuidanceAddonConfig = serde_json::from_value(serde_json::json!({
            "id":"one", "program":"python", "spi_version":3, "timeout_ms":2000,
            "args":["-c", "import sys,time,pathlib; sys.stdin.readline(); print('{}',flush=True); time.sleep(.15); pathlib.Path(sys.argv[1]).write_text('closed')", marker]
        })).unwrap();
        let mut session = Session::start(&config).unwrap();
        assert_eq!(session.close(), ReaderExit::Reaped);
        assert_eq!(std::fs::read_to_string(&marker).unwrap(), "closed");
        std::fs::remove_file(marker).unwrap();
    }

    #[test]
    fn close_terminates_and_reaps_provider_that_does_not_exit() {
        use super::*;
        let config: GuidanceAddonConfig = serde_json::from_value(serde_json::json!({
            "id":"one", "program":"python", "spi_version":3, "timeout_ms":500,
            "args":["-c", "import sys,time; sys.stdin.readline(); print('{}',flush=True); time.sleep(30)"]
        })).unwrap();
        let mut session = Session::start(&config).unwrap();
        let started = Instant::now();
        assert_eq!(session.close(), ReaderExit::Reaped);
        assert!(started.elapsed() < Duration::from_secs(5));
        assert!(session.child.try_wait().unwrap().is_some());
    }
    #[test]
    fn optimizer_rejects_v3_resources_in_legacy_or_mixed_configs() {
        use super::*;
        let resource = serde_json::json!({"kind":"features","path":"/trusted/features","access":"read_only",
            "consistency":{"kind":"snapshot","generation":"sha256:abc"}});
        let mut value = serde_json::json!({"id":"one","program":"unused","spi_version":2,"resources_v3":[resource]});
        let config: GuidanceAddonConfig = serde_json::from_value(value.clone()).unwrap();
        assert!(Session::start(&config).is_err());
        value["spi_version"] = serde_json::json!(3);
        value["resources"] =
            serde_json::json!([{"kind":"history","path":"/trusted/history","access":"read_only"}]);
        let config: GuidanceAddonConfig = serde_json::from_value(value.clone()).unwrap();
        assert!(Session::start(&config).is_err());
        value["resources"] = serde_json::json!([resource]);
        assert!(serde_json::from_value::<GuidanceAddonConfig>(value).is_err());
    }
    #[test]
    fn real_v3_session_receives_exact_snapshot_resource() {
        use super::*;
        let provider = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/synthetic/guidance-v3-target-provider.py");
        let resource = serde_json::json!({"kind":"features", "path":"/trusted/features.sqlite", "access":"read_only",
            "consistency":{"kind":"snapshot","generation":"sha256:012345"}});
        let config: GuidanceAddonConfig = serde_json::from_value(serde_json::json!({
            "id":"one", "program":"python", "args":[provider,"one"], "spi_version":3,
            "options":{"expected_resource":resource}, "artifacts":[], "resources":[],
            "resources_v3":[resource], "timeout_ms":5000
        }))
        .unwrap();
        let policy = [GuidancePolicyEntry {
            provider_id: "one".into(),
            channel: "track".into(),
            weight: 0.5,
            target_percent: None,
        }];
        let mut host = GuidanceHost::start(&[config]);
        host.prepare("job", vec![], &policy);
        assert_eq!(
            host.diagnostics[0].state, "prepared",
            "{:?}",
            host.diagnostics
        );
    }
    #[test]
    fn v3_batches_large_candidate_cohort_in_one_provider_session() {
        let provider = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/synthetic/guidance-v3-bounded-provider.py");
        let config: GuidanceAddonConfig = serde_json::from_value(serde_json::json!({
            "id":"bounded-provider", "program":"python", "args":[provider], "spi_version":3,
            "options":{}, "artifacts":[], "resources":[], "timeout_ms":5000
        }))
        .unwrap();
        let policy = [GuidancePolicyEntry {
            provider_id: "bounded-provider".into(),
            channel: "rating".into(),
            weight: 0.5,
            target_percent: None,
        }];
        let mut session = Session::start(&config).unwrap();
        session.prepare_v3("job", vec![], &policy).unwrap();
        let candidates: Vec<Candidate> = (0..201)
            .map(|i| {
                serde_json::from_value(serde_json::json!({"candidate_id":format!("c{i:03}")}))
                    .unwrap()
            })
            .collect();
        let context = ScoreContext {
            scope: GuidanceScope::Global,
            left_anchor_id: None,
            right_anchor_id: None,
            context_track_ids: vec![],
        };
        let signals = session.score_v3("request", context, candidates).unwrap();
        assert_eq!(signals.len(), 201);
        assert_eq!(signals[0].signal.candidate_id, "c000");
        assert_eq!(signals[200].signal.candidate_id, "c200");
        assert_eq!(session.score_batches, 2);
        for (count, expected_batches) in [(0, 1), (1, 1), (199, 1), (200, 1), (401, 3)] {
            let candidates: Vec<Candidate> = (0..count)
                .map(|i| {
                    serde_json::from_value(serde_json::json!({"candidate_id":format!("c{i:03}")}))
                        .unwrap()
                })
                .collect();
            let context = ScoreContext {
                scope: GuidanceScope::Global,
                left_anchor_id: None,
                right_anchor_id: None,
                context_track_ids: vec![],
            };
            let before = session.score_batches;
            let signals = session
                .score_v3(&format!("boundary-{count}"), context, candidates)
                .unwrap();
            assert_eq!(signals.len(), count);
            assert_eq!(session.score_batches - before, expected_batches);
        }
        let duplicate: Vec<Candidate> = (0..201).map(|i| serde_json::from_value(
            serde_json::json!({"candidate_id":format!("c{:03}", if i == 200 { 0 } else { i })})).unwrap()).collect();
        let context = ScoreContext {
            scope: GuidanceScope::Global,
            left_anchor_id: None,
            right_anchor_id: None,
            context_track_ids: vec![],
        };
        assert!(session.score_v3("duplicate", context, duplicate).is_err());
        assert_eq!(session.close(), ReaderExit::Reaped);
    }
    #[test]
    fn v3_later_batch_failure_does_not_apply_partial_guidance_and_reader_is_reaped() {
        let provider = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/synthetic/guidance-v3-bounded-provider.py");
        for mode in ["fail-second", "bad-second"] {
            let config: GuidanceAddonConfig = serde_json::from_value(serde_json::json!({
            "id":"bounded-provider", "program":"python", "args":[provider,mode], "spi_version":3,
            "options":{}, "artifacts":[], "resources":[], "timeout_ms":5000
        })).unwrap();
            let policy = [GuidancePolicyEntry {
                provider_id: "bounded-provider".into(),
                channel: "rating".into(),
                weight: 0.5,
                target_percent: None,
            }];
            let mut host = GuidanceHost::start(&[config]);
            host.prepare("job", vec![], &policy);
            let candidates: Vec<Candidate> = (0..201)
                .map(|i| {
                    serde_json::from_value(serde_json::json!({"candidate_id":format!("c{i:03}")}))
                        .unwrap()
                })
                .collect();
            let indices = candidates
                .iter()
                .enumerate()
                .map(|(i, c)| (c.candidate_id.clone(), i))
                .collect();
            let context = ScoreContext {
                scope: GuidanceScope::Global,
                left_anchor_id: None,
                right_anchor_id: None,
                context_track_ids: vec![],
            };
            let result = host.score(
                "request",
                context,
                candidates,
                &GuidanceWeights::from_policy(&policy),
                &indices,
            );
            assert!(result.adjustment_by_candidate.is_empty());
            assert!(result.contributions_by_candidate.is_empty());
            assert!(result
                .diagnostics
                .iter()
                .any(|entry| entry.state == "failed"));
            assert_eq!(host.sessions[0].close(), ReaderExit::Reaped);
        }
    }

    #[test]
    fn failing_v3_provider_does_not_discard_healthy_provider_guidance() {
        let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/synthetic");
        let failed = fixtures.join("guidance-v3-bounded-provider.py");
        let healthy = fixtures.join("guidance-v3-target-provider.py");
        for mode in ["fail-second", "bad-second", "timeout-second"] {
            let configs: Vec<GuidanceAddonConfig> = serde_json::from_value(serde_json::json!([
                {"id":"bounded-provider", "program":"python", "args":[failed,mode],
             "spi_version":3, "options":{}, "timeout_ms":5000},
                {"id":"one", "program":"python", "args":[healthy,"one"],
                 "spi_version":3, "options":{}, "timeout_ms":5000}
            ]))
            .unwrap();
            let policy = [
                GuidancePolicyEntry {
                    provider_id: "bounded-provider".into(),
                    channel: "rating".into(),
                    weight: 0.5,
                    target_percent: None,
                },
                GuidancePolicyEntry {
                    provider_id: "one".into(),
                    channel: "track".into(),
                    weight: 0.5,
                    target_percent: None,
                },
            ];
            let mut host = GuidanceHost::start(&configs);
            host.prepare("job", vec![], &policy);
            let candidates: Vec<Candidate> = (0..201)
                .map(|i| {
                    serde_json::from_value(serde_json::json!({"candidate_id":format!("c{i:03}")}))
                        .unwrap()
                })
                .collect();
            let indices = candidates
                .iter()
                .enumerate()
                .map(|(i, candidate)| (candidate.candidate_id.clone(), i))
                .collect();
            let context = ScoreContext {
                scope: GuidanceScope::Global,
                left_anchor_id: None,
                right_anchor_id: None,
                context_track_ids: vec![],
            };
            let result = host.score(
                "request",
                context,
                candidates,
                &GuidanceWeights::from_policy(&policy),
                &indices,
            );
            assert!(result
                .diagnostics
                .iter()
                .any(|entry| entry.configured_id == "bounded-provider" && entry.state == "failed"));
            if mode == "timeout-second" {
                assert!(result.diagnostics.iter().any(|entry| entry.configured_id
                    == "bounded-provider"
                    && entry.state == "failed"
                    && entry
                        .message
                        .as_deref()
                        .is_some_and(|message| message.contains("timeout"))));
            }
            assert_eq!(
                result.contributions_by_candidate.len(),
                201,
                "{:?}",
                result.diagnostics
            );
            assert!(result
                .contributions_by_candidate
                .values()
                .flatten()
                .all(|entry| entry.provider_id == "one"));
            assert_eq!(result.adjustment_by_candidate.len(), 201);
            assert!(result
                .adjustment_by_candidate
                .values()
                .all(|adjustment| (*adjustment - 0.25).abs() < 1e-12));
            let readers = host.finish_readers();
            assert_eq!(readers.len(), 2);
            assert!(readers
                .iter()
                .all(|reader| reader.state == ReaderExit::Reaped));
        }
    }
    #[test]
    fn conflicting_active_target_shares_are_suppressed_without_dropping_other_channels() {
        use super::*;
        use bliss_playlist_guidance_spi::negotiation::{ChannelDiagnostic, ChannelStatus};
        use bliss_playlist_guidance_spi::policy::HostPolicyKind;
        use bliss_playlist_guidance_spi::V3ChannelSelection;
        let report = |provider: &str, scope, status, target| V3NegotiationReport {
            provider_id: provider.into(),
            scope,
            channels: BTreeMap::from([(
                "artist".into(),
                ChannelDiagnostic {
                    status,
                    reason: None,
                    details: vec![],
                },
            )]),
            selected_channels: BTreeMap::from([(
                "artist".into(),
                V3ChannelSelection {
                    channel: "artist".into(),
                    policy: HostPolicyKind::TargetShare,
                    weight: 1.0,
                    target_percent: Some(target),
                },
            )]),
        };
        let one = report("one", GuidanceScope::Global, ChannelStatus::Active, 75);
        let same = report("one", GuidanceScope::Edge, ChannelStatus::Active, 75);
        let inactive = report(
            "other",
            GuidanceScope::Global,
            ChannelStatus::Unsupported,
            75,
        );
        assert!(conflicting_target_channels([&one, &same, &inactive]).is_empty());
        let other = report("other", GuidanceScope::Global, ChannelStatus::Active, 70);
        let conflicts = conflicting_target_channels([&one, &same, &other]);
        assert_eq!(
            conflicts,
            BTreeSet::from([
                ("one".into(), "artist".into()),
                ("other".into(), "artist".into())
            ])
        );
        assert!(!conflicts.contains(&("one".into(), "track".into())));
    }

    #[test]
    fn real_v3_sessions_keep_bounded_channels_when_target_shares_conflict() {
        use super::*;
        let provider = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/synthetic/guidance-v3-target-provider.py");
        let configs: Vec<GuidanceAddonConfig> = ["one", "other"]
            .into_iter()
            .map(|id| {
                serde_json::from_value(
                    serde_json::json!({"id":id, "program":"python", "args":[provider,id],
                "spi_version":3, "options":{}, "artifacts":[], "resources":[], "timeout_ms":5000}),
                )
                .unwrap()
            })
            .collect();
        let policies: Vec<_> = ["one", "other"]
            .into_iter()
            .flat_map(|id| {
                [
                    GuidancePolicyEntry {
                        provider_id: id.into(),
                        channel: "artist".into(),
                        weight: 1.0,
                        target_percent: Some(75),
                    },
                    GuidancePolicyEntry {
                        provider_id: id.into(),
                        channel: "track".into(),
                        weight: 0.5,
                        target_percent: None,
                    },
                ]
            })
            .collect();
        let mut host = GuidanceHost::start(&configs);
        host.prepare("job", vec![], &policies);
        assert_eq!(
            host.diagnostics
                .iter()
                .filter(|d| d.state == "policy_conflict")
                .count(),
            2,
            "{:?}",
            host.diagnostics
        );
        let candidates: Vec<Candidate> =
            serde_json::from_value(serde_json::json!([{"candidate_id":"a"}])).unwrap();
        let batch = host.score(
            "r",
            ScoreContext {
                scope: GuidanceScope::Global,
                left_anchor_id: None,
                right_anchor_id: None,
                context_track_ids: vec![],
            },
            candidates,
            &GuidanceWeights::from_policy(&policies),
            &BTreeMap::from([("a".into(), 0)]),
        );
        let contributions = &batch.contributions_by_candidate[&0];
        assert_eq!(contributions.len(), 2, "{:?}", batch.diagnostics);
        assert!(contributions.iter().all(|item| item.channel == "track"));
        assert_eq!(batch.observed, 2);
    }
    use super::*;
    use bliss_playlist_guidance_spi::policy::{
        saturating_time_signal, GuidancePolicyEntry, HostPolicyKind,
    };
    use serde_json::Value;

    #[test]
    fn v3_edge_scoring_keeps_global_only_channels_without_double_counting() {
        use bliss_playlist_guidance_spi::negotiation::{ChannelDiagnostic, ChannelStatus};
        let report = |scope, active: &[&str]| V3NegotiationReport {
            provider_id: "example".into(),
            scope,
            channels: active
                .iter()
                .map(|name| {
                    (
                        (*name).into(),
                        ChannelDiagnostic {
                            status: ChannelStatus::Active,
                            reason: None,
                            details: vec![],
                        },
                    )
                })
                .collect(),
            selected_channels: BTreeMap::new(),
        };
        let reports = vec![
            report(GuidanceScope::Edge, &["edge_only", "both"]),
            report(GuidanceScope::Global, &["global_only", "both"]),
        ];
        let selected = ["edge_only", "global_only", "both"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let batches = v3_score_batches(&reports, &GuidanceScope::Edge, &selected);
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].0, GuidanceScope::Edge);
        assert_eq!(
            batches[0].1,
            BTreeSet::from(["edge_only".into(), "both".into()])
        );
        assert_eq!(batches[1].0, GuidanceScope::Global);
        assert_eq!(batches[1].1, BTreeSet::from(["global_only".into()]));
        let global = v3_score_batches(&reports, &GuidanceScope::Global, &selected);
        assert_eq!(global.len(), 1);
        assert_eq!(
            global[0].1,
            BTreeSet::from(["global_only".into(), "both".into()])
        );
        let only_global = BTreeSet::from(["global_only".into()]);
        let fallback = v3_score_batches(&reports, &GuidanceScope::Edge, &only_global);
        assert_eq!(fallback, vec![(GuidanceScope::Global, only_global)]);
        assert!(v3_score_batches(&reports, &GuidanceScope::Edge, &BTreeSet::new()).is_empty());
    }

    #[test]
    fn v3_mixed_scope_provider_contributes_edge_and_global_signals() {
        let provider = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/synthetic/guidance-v3-mixed-provider.py");
        let config: GuidanceAddonConfig = serde_json::from_value(serde_json::json!({
            "id":"mixed-provider", "program":"python", "args":[provider], "spi_version":3,
            "options":{}, "artifacts":[], "resources":[], "timeout_ms":5000
        }))
        .unwrap();
        let policy: Vec<_> = ["edge_only", "global_only", "both"]
            .into_iter()
            .map(|channel| GuidancePolicyEntry {
                provider_id: "mixed-provider".into(),
                channel: channel.into(),
                weight: 0.1,
                target_percent: None,
            })
            .collect();
        let mut host = GuidanceHost::start(&[config]);
        let anchors: Vec<Anchor> = serde_json::from_value(serde_json::json!([
            {"anchor_id":"left","candidate_id":"left"},
            {"anchor_id":"right","candidate_id":"right"}
        ]))
        .unwrap();
        host.prepare("job", anchors, &policy);
        assert_eq!(
            host.diagnostics[0].state, "prepared",
            "{:?}",
            host.diagnostics
        );
        let candidates: Vec<Candidate> = serde_json::from_value(serde_json::json!([
            {"candidate_id":"track-a"}
        ]))
        .unwrap();
        let batch = host.score(
            "mixed",
            ScoreContext {
                scope: GuidanceScope::Edge,
                left_anchor_id: Some("left".into()),
                right_anchor_id: Some("right".into()),
                context_track_ids: vec![],
            },
            candidates,
            &GuidanceWeights::from_policy(&policy),
            &BTreeMap::from([("track-a".into(), 0)]),
        );
        let channels: BTreeSet<_> = batch.contributions_by_candidate[&0]
            .iter()
            .map(|item| item.channel.as_str())
            .collect();
        assert_eq!(
            channels,
            BTreeSet::from(["edge_only", "global_only", "both"])
        );
        assert_eq!(batch.observed, 3, "{:?}", batch.diagnostics);
        let contribution = serde_json::to_value(&batch.contributions_by_candidate[&0][0]).unwrap();
        assert_eq!(
            contribution["explanations"][0]["message_key"],
            "fixture_match"
        );
        assert_eq!(contribution["explanations"][0]["parameters"]["count"], 2);
    }

    #[test]
    fn v3_batched_edge_scoring_also_preserves_global_only_channels() {
        let provider = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/synthetic/guidance-v3-mixed-provider.py");
        let config: GuidanceAddonConfig = serde_json::from_value(serde_json::json!({
            "id":"mixed-provider", "program":"python", "args":[provider,"bounded"], "spi_version":3,
            "options":{}, "artifacts":[], "resources":[], "timeout_ms":5000
        }))
        .unwrap();
        let policy: Vec<_> = ["edge_only", "global_only", "both"]
            .into_iter()
            .map(|channel| GuidancePolicyEntry {
                provider_id: "mixed-provider".into(),
                channel: channel.into(),
                weight: 0.1,
                target_percent: None,
            })
            .collect();
        let anchors: Vec<Anchor> = serde_json::from_value(serde_json::json!([
            {"anchor_id":"left","candidate_id":"left"}, {"anchor_id":"right","candidate_id":"right"}
        ]))
        .unwrap();
        let mut host = GuidanceHost::start(&[config]);
        host.prepare("job", anchors, &policy);
        let candidates: Vec<Candidate> = (0..201)
            .map(|i| {
                serde_json::from_value(serde_json::json!({"candidate_id":format!("c{i:03}")}))
                    .unwrap()
            })
            .collect();
        let indices = candidates
            .iter()
            .enumerate()
            .map(|(i, c)| (c.candidate_id.clone(), i))
            .collect();
        let context = ScoreContext {
            scope: GuidanceScope::Edge,
            left_anchor_id: Some("left".into()),
            right_anchor_id: Some("right".into()),
            context_track_ids: vec![],
        };
        let result = host.score(
            "mixed",
            context,
            candidates,
            &GuidanceWeights::from_policy(&policy),
            &indices,
        );
        assert_eq!(host.sessions[0].score_batches, 4);
        assert_eq!(result.contributions_by_candidate.len(), 201);
        for index in [0, 199, 200] {
            let channels: BTreeSet<_> = result.contributions_by_candidate[&index]
                .iter()
                .map(|c| c.channel.as_str())
                .collect();
            assert_eq!(
                channels,
                BTreeSet::from(["edge_only", "global_only", "both"])
            );
        }
        assert_eq!(host.sessions[0].close(), ReaderExit::Reaped);
    }

    #[test]
    #[ignore = "requires BLISS_V3_LIBRARY_SIGNALS pointing to the built v3 provider"]
    fn optimizer_applies_global_v3_guidance_during_edge_scoring() {
        use sha2::{Digest, Sha256};
        let provider = std::env::var("BLISS_V3_LIBRARY_SIGNALS").unwrap();
        let dir = std::env::temp_dir().join(format!("optimizer-v3-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let database = dir.join("persist.sqlite");
        let db = rusqlite::Connection::open(&database).unwrap();
        db.execute_batch("CREATE TABLE tracks_persistent(urlmd5 TEXT PRIMARY KEY, playCount INTEGER, lastPlayed INTEGER, added INTEGER); INSERT INTO tracks_persistent VALUES ('track-a', 1, 800, 100), ('track-b', 9, 900, 200);").unwrap();
        drop(db);
        let artifact = dir.join("candidates.json");
        let bytes = serde_json::to_vec(&serde_json::json!({"schema_version":1,"schema_identity":"eligible-candidate-identities-v1","candidates":[{"candidate_id":"a","lms_urlmd5":"track-a"},{"candidate_id":"b","lms_urlmd5":"track-b"}]})).unwrap();
        std::fs::write(&artifact, &bytes).unwrap();
        let config: GuidanceAddonConfig = serde_json::from_value(serde_json::json!({
            "id":"library-signals-guidance", "program":provider, "spi_version":3,
            "options":{"as_of_unix_seconds":1000},
            "artifacts":[{"kind":"eligible-candidate-identities-v1","path":artifact,"sha256":format!("{:x}", Sha256::digest(&bytes))}],
            "resources":[{"kind":"lms-persist-sqlite-v1","path":database,"access":"read_only"}], "timeout_ms":5000
        })).unwrap();
        let policy = vec![GuidancePolicyEntry {
            provider_id: "library-signals-guidance".into(),
            channel: "playcount".into(),
            weight: -0.8,
            target_percent: None,
        }];
        let mut host = GuidanceHost::start(&[config]);
        let anchors: Vec<Anchor> = serde_json::from_value(serde_json::json!([
            {"anchor_id":"left","candidate_id":"left"}, {"anchor_id":"right","candidate_id":"right"}
        ]))
        .unwrap();
        host.prepare("job", anchors, &policy);
        assert_eq!(
            host.diagnostics[0].state, "prepared",
            "{:?}",
            host.diagnostics
        );
        let candidates: Vec<Candidate> = serde_json::from_value(serde_json::json!([{"candidate_id":"a","lms_urlmd5":"track-a"},{"candidate_id":"b","lms_urlmd5":"track-b"}])).unwrap();
        let index = BTreeMap::from([("a".into(), 0), ("b".into(), 1)]);
        let weights = GuidanceWeights::from_policy(&policy);
        let context = ScoreContext {
            scope: GuidanceScope::Global,
            left_anchor_id: None,
            right_anchor_id: None,
            context_track_ids: vec![],
        };
        let batch = host.score(
            "global",
            context.clone(),
            candidates.clone(),
            &weights,
            &index,
        );
        assert_eq!(batch.observed, 2, "{:?}", batch.diagnostics);
        assert!(batch
            .adjustment_by_candidate
            .values()
            .any(|value| *value != 0.0));
        let edge = ScoreContext {
            scope: GuidanceScope::Edge,
            left_anchor_id: Some("left".into()),
            right_anchor_id: Some("right".into()),
            context_track_ids: vec![
                "left".into(),
                "right".into(),
                "newly-selected-candidate".into(),
            ],
        };
        let edge_batch = host.score("edge", edge, candidates.clone(), &weights, &index);
        assert_eq!(edge_batch.observed, 2, "{:?}", edge_batch.diagnostics);
        let again = host.score("again", context, candidates, &weights, &index);
        assert_eq!(again.observed, 2, "{:?}", again.diagnostics);
        drop(host);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[ignore = "requires BLISS_V3_LASTFM and BLISS_V3_LISTENBRAINZ native binaries"]
    fn optimizer_scores_two_real_v3_similarity_providers_together() {
        exercise_real_v3_providers(false);
    }

    #[test]
    #[ignore = "requires BLISS_V3_LASTFM and a dummy BLISS_GUIDANCE_LASTFM_API_KEY"]
    fn optimizer_scores_real_lastfm_direct_artist_response() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        let provider = std::env::var("BLISS_V3_LASTFM").unwrap();
        assert_eq!(
            std::env::var("BLISS_GUIDANCE_LASTFM_API_KEY").unwrap(),
            "test-key"
        );
        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        server.set_nonblocking(true).unwrap();
        let endpoint = format!("http://{}", server.local_addr().unwrap());
        let worker = std::thread::spawn(move || {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(8);
            loop {
                match server.accept() {
                    Ok((mut stream, _)) => {
                        let mut request = [0; 8192];
                        let length = stream.read(&mut request).unwrap();
                        assert!(String::from_utf8_lossy(&request[..length])
                            .contains("artist.getSimilar"));
                        let body = r#"{"similarartists":{"artist":[{"name":"Related Artist","mbid":"related-artist","match":"0.8"}]}}"#;
                        write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body).unwrap();
                        break;
                    }
                    Err(error)
                        if error.kind() == std::io::ErrorKind::WouldBlock
                            && std::time::Instant::now() < deadline =>
                    {
                        std::thread::sleep(std::time::Duration::from_millis(10))
                    }
                    Err(error) => panic!("mock Last.fm server: {error}"),
                }
            }
        });
        let dir =
            std::env::temp_dir().join(format!("optimizer-v3-direct-lastfm-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let config: GuidanceAddonConfig = serde_json::from_value(serde_json::json!({
            "id":"lastfm-guidance", "program":provider, "spi_version":3, "timeout_ms":10000,
            "options":{"acquisition_mode":"direct","api_endpoint":endpoint,
                "store_path":dir.join("lastfm.sqlite"),"request_deadline_ms":5000,"max_concurrent_requests":1},
            "artifacts":[],"resources":[]
        })).unwrap();
        let policies = vec![GuidancePolicyEntry {
            provider_id: "lastfm-guidance".into(),
            channel: "lastfm_artist".into(),
            weight: 0.5,
            target_percent: None,
        }];
        let anchors: Vec<Anchor> = serde_json::from_value(serde_json::json!([
            {"anchor_id":"seed","candidate_id":"seed","artist":"Seed Artist","artist_mbids":["seed-artist"]}
        ])).unwrap();
        let candidates: Vec<Candidate> = serde_json::from_value(serde_json::json!([
            {"candidate_id":"candidate","artist":"Related Artist","artist_mbids":["related-artist"]}
        ]))
        .unwrap();
        let mut host = GuidanceHost::start(&[config]);
        host.prepare("direct", anchors, &policies);
        let batch = host.score(
            "direct-score",
            ScoreContext {
                scope: GuidanceScope::Edge,
                left_anchor_id: Some("seed".into()),
                right_anchor_id: None,
                context_track_ids: vec![],
            },
            candidates,
            &GuidanceWeights::from_policy(&policies),
            &BTreeMap::from([("candidate".into(), 0)]),
        );
        assert_eq!(batch.observed, 1, "{:?}", batch.diagnostics);
        assert!(batch.adjustment_by_candidate[&0] > 0.0);
        drop(host);
        worker.join().unwrap();
        for attempt in 0..100 {
            match std::fs::remove_dir_all(&dir) {
                Ok(()) => break,
                Err(error) if attempt == 99 => panic!("temporary cleanup failed: {error}"),
                Err(_) => std::thread::sleep(std::time::Duration::from_millis(50)),
            }
        }
    }

    #[test]
    #[ignore = "requires BLISS_V3_LASTFM, BLISS_V3_LISTENBRAINZ and BLISS_V3_LIBRARY_SIGNALS"]
    fn optimizer_scores_all_three_real_v3_providers_together() {
        exercise_real_v3_providers(true);
    }

    fn exercise_real_v3_providers(include_library: bool) {
        use sha2::{Digest, Sha256};
        use std::io::{Read, Write};
        use std::net::TcpListener;
        let lastfm = std::env::var("BLISS_V3_LASTFM").unwrap();
        let listenbrainz = std::env::var("BLISS_V3_LISTENBRAINZ").unwrap();
        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        server.set_nonblocking(true).unwrap();
        let endpoint = format!("http://{}", server.local_addr().unwrap());
        let worker = std::thread::spawn(move || {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            loop {
                match server.accept() {
                    Ok((mut stream, _)) => {
                        stream.set_nonblocking(false).unwrap();
                        let mut request = [0; 4096];
                        assert!(stream.read(&mut request).unwrap() > 0);
                        let body = r#"[{"artist_mbid":"related-artist","name":"Related Artist","score":100}]"#;
                        write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body).unwrap();
                        break;
                    }
                    Err(error)
                        if error.kind() == std::io::ErrorKind::WouldBlock
                            && std::time::Instant::now() < deadline =>
                    {
                        std::thread::sleep(std::time::Duration::from_millis(10))
                    }
                    Err(error) => panic!("mock ListenBrainz server: {error}"),
                }
            }
        });
        let dir =
            std::env::temp_dir().join(format!("optimizer-v3-similarity-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let artifact = dir.join("evidence.json");
        let bytes = serde_json::to_vec(&serde_json::json!({"schema_version":1,"edges":[
            {"source":{"kind":"track","id":"seed"},"resolved_candidate_id":"candidate",
             "raw_score":0.9,"identity_confidence":0.8}
        ]}))
        .unwrap();
        std::fs::write(&artifact, &bytes).unwrap();
        let mut configs: Vec<GuidanceAddonConfig> = serde_json::from_value(serde_json::json!([
            {"id":"lastfm-guidance","program":lastfm,"spi_version":3,"timeout_ms":10000,
             "options":{"acquisition_mode":"artifact"},"artifacts":[{"kind":"resolved-lastfm-evidence-v1",
             "path":artifact,"sha256":format!("{:x}",Sha256::digest(&bytes))}],"resources":[]},
            {"id":"listenbrainz-guidance","program":listenbrainz,"spi_version":3,"timeout_ms":10000,
             "options":{"acquisition_mode":"listenbrainz","api_endpoint":endpoint,"store_path":dir.join("listenbrainz.sqlite"),
                "request_deadline_ms":5000,"max_concurrent_requests":1},"artifacts":[],"resources":[]}
        ])).unwrap();
        let mut policies: Vec<_> = [
            ("lastfm-guidance", "lastfm_track"),
            ("listenbrainz-guidance", "listenbrainz_artist"),
        ]
        .into_iter()
        .map(|(provider, channel)| GuidancePolicyEntry {
            provider_id: provider.into(),
            channel: channel.into(),
            weight: 0.2,
            target_percent: None,
        })
        .collect();
        if include_library {
            let provider = std::env::var("BLISS_V3_LIBRARY_SIGNALS").unwrap();
            let database = dir.join("persist.sqlite");
            let db = rusqlite::Connection::open(&database).unwrap();
            db.execute_batch("CREATE TABLE tracks_persistent(urlmd5 TEXT PRIMARY KEY, playCount INTEGER, lastPlayed INTEGER, added INTEGER); INSERT INTO tracks_persistent VALUES ('track-a', 1, 800, 100), ('track-b', 9, 900, 200);").unwrap();
            drop(db);
            let path = dir.join("candidate-identities.json");
            let bytes = serde_json::to_vec(&serde_json::json!({"schema_version":1,"schema_identity":"eligible-candidate-identities-v1","candidates":[{"candidate_id":"candidate","lms_urlmd5":"track-a"},{"candidate_id":"other","lms_urlmd5":"track-b"}]})).unwrap();
            std::fs::write(&path, &bytes).unwrap();
            configs.push(serde_json::from_value(serde_json::json!({
                "id":"library-signals-guidance", "program":provider, "spi_version":3, "timeout_ms":10000,
                "options":{"as_of_unix_seconds":1000},
                "artifacts":[{"kind":"eligible-candidate-identities-v1","path":path,"sha256":format!("{:x}",Sha256::digest(&bytes))}],
                "resources":[{"kind":"lms-persist-sqlite-v1","path":database,"access":"read_only"}]
            })).unwrap());
            policies.push(GuidancePolicyEntry {
                provider_id: "library-signals-guidance".into(),
                channel: "playcount".into(),
                weight: -0.8,
                target_percent: None,
            });
        }
        let anchors: Vec<Anchor> = serde_json::from_value(serde_json::json!([
            {"anchor_id":"seed","candidate_id":"seed","artist":"Seed Artist","artist_mbids":["seed-artist"]}
        ])).unwrap();
        let mut host = GuidanceHost::start(&configs);
        host.prepare("combined", anchors, &policies);
        assert!(
            host.diagnostics
                .iter()
                .all(|entry| entry.state == "prepared"),
            "{:?}",
            host.diagnostics
        );
        let mut candidates: Vec<Candidate> = serde_json::from_value(serde_json::json!([
            {"candidate_id":"candidate","artist":"Related Artist","artist_mbids":["related-artist"],"lms_urlmd5":"track-a"}
        ]))
        .unwrap();
        if include_library {
            candidates.push(
                serde_json::from_value(
                    serde_json::json!({"candidate_id":"other","lms_urlmd5":"track-b"}),
                )
                .unwrap(),
            );
        }
        let index = BTreeMap::from([("candidate".into(), 0), ("other".into(), 1)]);
        let batch = host.score(
            "combined-score",
            ScoreContext {
                scope: GuidanceScope::Edge,
                left_anchor_id: Some("seed".into()),
                right_anchor_id: None,
                context_track_ids: vec![],
            },
            candidates.clone(),
            &GuidanceWeights::from_policy(&policies),
            &index,
        );
        assert_eq!(
            batch.observed,
            if include_library { 4 } else { 2 },
            "{:?}",
            batch.diagnostics
        );
        let providers: BTreeSet<_> = batch.contributions_by_candidate[&0]
            .iter()
            .map(|item| item.provider_id.as_str())
            .collect();
        let mut expected = BTreeSet::from(["lastfm-guidance", "listenbrainz-guidance"]);
        if include_library {
            expected.insert("library-signals-guidance");
        }
        assert_eq!(providers, expected);
        // A selected spacing track was not present when these real providers
        // prepared. The known source must still supply global similarity,
        // and the live sessions must remain usable for the next edge.
        let dynamic = host.score(
            "combined-dynamic",
            ScoreContext {
                scope: GuidanceScope::Edge,
                left_anchor_id: Some("seed".into()),
                right_anchor_id: Some("bliss-row-99".into()),
                context_track_ids: vec!["seed".into(), "bliss-row-99".into()],
            },
            candidates.clone(),
            &GuidanceWeights::from_policy(&policies),
            &index,
        );
        assert_eq!(
            dynamic.observed,
            if include_library { 4 } else { 2 },
            "{:?}",
            dynamic.diagnostics
        );
        assert!(dynamic.contributions_by_candidate[&0]
            .iter()
            .all(|item| item.scope == GuidanceScope::Global));
        assert!(dynamic
            .diagnostics
            .iter()
            .all(|item| item.state == "prepared"));
        if include_library {
            let library = dynamic
                .diagnostics
                .iter()
                .find(|item| item.configured_id == "library-signals-guidance")
                .unwrap();
            assert!(
                library.message.is_none(),
                "a global-only provider loses no edge context: {library:?}"
            );
        }
        let explanation_keys: BTreeSet<_> = batch.contributions_by_candidate[&0]
            .iter()
            .filter(|item| item.provider_id != "library-signals-guidance")
            .flat_map(|item| {
                item.explanations
                    .iter()
                    .map(|explanation| explanation.message_key.as_str())
            })
            .collect();
        assert_eq!(
            explanation_keys,
            BTreeSet::from(["lastfm.similar_track", "listenbrainz.similar_artist"])
        );
        let empty_candidates: Vec<Candidate> = serde_json::from_value(serde_json::json!([
            {"candidate_id":"unmatched"}
        ]))
        .unwrap();
        let neutral = host.score(
            "combined-neutral",
            ScoreContext {
                scope: GuidanceScope::Edge,
                left_anchor_id: Some("seed".into()),
                right_anchor_id: None,
                context_track_ids: vec![],
            },
            empty_candidates,
            &GuidanceWeights::from_policy(&policies),
            &BTreeMap::from([("unmatched".into(), 1)]),
        );
        assert_eq!(neutral.observed, 0, "{:?}", neutral.diagnostics);
        let again = host.score(
            "combined-again",
            ScoreContext {
                scope: GuidanceScope::Edge,
                left_anchor_id: Some("seed".into()),
                right_anchor_id: None,
                context_track_ids: vec![],
            },
            candidates,
            &GuidanceWeights::from_policy(&policies),
            &index,
        );
        assert_eq!(
            again.observed,
            if include_library { 4 } else { 2 },
            "{:?}",
            again.diagnostics
        );
        drop(host);
        worker.join().unwrap();
        // The provider may briefly retain the SQLite file in its persistence
        // worker after the scoring session has closed, especially on Windows.
        for attempt in 0..100 {
            match std::fs::remove_dir_all(&dir) {
                Ok(()) => break,
                Err(error) if attempt == 99 => panic!("temporary cleanup failed: {error}"),
                Err(_) => std::thread::sleep(std::time::Duration::from_millis(50)),
            }
        }
    }

    #[test]
    fn provider_log_events_are_preserved_in_prepare_then_score_order() {
        let mut retained = Vec::new();
        retain_log_events(
            &mut retained,
            &bliss_playlist_guidance_spi::Diagnostics {
                details: Some(serde_json::json!({
                    "log_events_v1": [{
                        "event_version": "guidance_log_event_v1",
                        "level": "info",
                        "phase": "prepare",
                        "event": "library_signals_prepared",
                        "provider_id": "library-signals-guidance"
                    }]
                })),
                ..Default::default()
            },
        );
        retain_log_events(
            &mut retained,
            &bliss_playlist_guidance_spi::Diagnostics {
                details: Some(serde_json::json!({
                    "log_events_v1": [{
                        "event_version": "guidance_log_event_v1",
                        "level": "debug",
                        "phase": "score",
                        "event": "library_signals_scored",
                        "provider_id": "library-signals-guidance"
                    }]
                })),
                ..Default::default()
            },
        );

        assert_eq!(
            retained
                .iter()
                .map(|event| event["event"].as_str().unwrap())
                .collect::<Vec<_>>(),
            vec!["library_signals_prepared", "library_signals_scored"],
        );
    }

    #[test]
    fn frozen_parity_fixture_covers_bliss_only_lastfm_modes_and_date_channels() {
        let fixture: Value = serde_json::from_str(include_str!(
            "../fixtures/synthetic/guidance-parity-v1.json"
        ))
        .expect("parity fixture is valid JSON");

        assert_eq!(fixture["schema_version"], Value::from(1));
        assert_eq!(
            fixture["as_of_unix_seconds"],
            Value::from(1_704_067_200_i64)
        );

        assert!(fixture["lastfm_artifact"]["edges"].is_array());
        assert!(fixture["lyrion_tracks_persistent"].is_array());

        let candidate_ids = fixture["candidate_ids"]
            .as_array()
            .expect("candidate IDs are an array")
            .iter()
            .map(|value| value.as_str().expect("candidate ID is a string").to_owned())
            .collect::<Vec<_>>();
        let candidate_index = candidate_ids
            .iter()
            .enumerate()
            .map(|(index, id)| (id.clone(), index))
            .collect::<BTreeMap<_, _>>();
        let signals = fixture["provider_signals"]
            .as_array()
            .expect("provider signals are an array")
            .iter()
            .map(|entry| ProviderSignal {
                explanations: Vec::new(),
                provider_id: entry["provider_id"]
                    .as_str()
                    .expect("provider ID is a string")
                    .to_owned(),
                signal: serde_json::from_value(entry["signal"].clone())
                    .expect("signal matches the SPI contract"),
            })
            .collect::<Vec<_>>();

        let bliss_only = aggregate_batch(
            signals.clone(),
            &GuidanceWeights::default(),
            &candidate_index,
        );
        assert!(bliss_only.adjustment_by_candidate.is_empty());

        let bounded: Vec<GuidancePolicyEntry> =
            serde_json::from_value(fixture["policies"]["bounded_artist"].clone())
                .expect("bounded artist policy is valid");
        let bounded = aggregate_batch(
            signals.clone(),
            &GuidanceWeights::from_policy(&bounded),
            &candidate_index,
        );
        let artist = candidate_index["candidate-artist"];
        assert!((bounded.adjustment_by_candidate[&artist] - 0.18).abs() < 1e-12);

        let target: Vec<GuidancePolicyEntry> =
            serde_json::from_value(fixture["policies"]["target_artist"].clone())
                .expect("target-share artist policy is valid");
        let target_weights = GuidanceWeights::from_policy(&target);
        let target_batch = aggregate_batch(signals, &target_weights, &candidate_index);
        let selection_weights = target_weights.target_share_weights(
            &(0..candidate_ids.len()).collect::<Vec<_>>(),
            &target_batch.contributions_by_candidate,
        );
        assert!(selection_weights[&artist] > 1.0);
        assert_eq!(
            selection_weights[&candidate_index["candidate-bliss-only"]],
            1.0
        );

        let timestamps = fixture["lyrion_tracks_persistent"]
            .as_array()
            .expect("Lyrion rows are an array");
        let as_of = fixture["as_of_unix_seconds"].as_i64().unwrap();
        let last_played_horizon = fixture["last_played_horizon_days"].as_i64().unwrap() * 86_400;
        let library_age_horizon = fixture["library_age_horizon_days"].as_i64().unwrap() * 86_400;
        assert_eq!(
            saturating_time_signal(
                timestamps[1]["lastPlayed"].as_i64(),
                as_of,
                last_played_horizon,
                true,
            ),
            Some(-1.0),
        );
        assert_eq!(
            saturating_time_signal(
                timestamps[2]["added"].as_i64(),
                as_of,
                library_age_horizon,
                false,
            ),
            Some(1.0),
        );
    }

    #[test]
    fn shared_policy_entries_drive_weights_and_target_share() {
        let weights = GuidanceWeights::from_policy(&[GuidancePolicyEntry {
            provider_id: "lastfm-guidance".to_owned(),
            channel: "lastfm_artist".to_owned(),
            weight: 0.8,
            target_percent: Some(75),
        }]);

        assert_eq!(weights.weight("lastfm-guidance", "lastfm_artist"), 0.8);
        assert!(weights.has_target_shares());
    }

    #[test]
    fn manifest_rejects_a_requested_policy_not_declared_by_the_provider() {
        let manifest = Manifest {
            spi_version: SPI_VERSION,
            provider_id: "lastfm-guidance".to_owned(),
            provider_version: "test".to_owned(),
            protocol: PROTOCOL_NAME.to_owned(),
            capabilities: vec![Capability::GlobalCandidateGuidance],
            channels: vec![ChannelDescriptor {
                channel: "lastfm_artist".to_owned(),
                scopes: vec![GuidanceScope::Global],
                supported_host_policies: vec![HostPolicyKind::BoundedInfluence],
            }],
            required_context: vec![],
            configuration_schema: None,
        };
        let policy = GuidancePolicyEntry {
            provider_id: "lastfm-guidance".to_owned(),
            channel: "lastfm_artist".to_owned(),
            weight: 0.0,
            target_percent: Some(75),
        };

        assert!(validate_manifest_policy(&manifest, &[policy]).is_err());
    }

    #[test]
    fn disabled_host_is_neutral() {
        let mut host = GuidanceHost::start(&[]);
        let batch = host.score(
            "test",
            ScoreContext {
                scope: GuidanceScope::Global,
                left_anchor_id: None,
                right_anchor_id: None,
                context_track_ids: vec![],
            },
            vec![],
            &GuidanceWeights::default(),
            &BTreeMap::new(),
        );
        assert!(batch.adjustment_by_candidate.is_empty());
        assert!(host.diagnostics.is_empty());
    }

    #[test]
    fn out_of_batch_signal_is_rejected_as_a_provider_failure() {
        let candidates = BTreeSet::from(["shortlist-a".to_owned(), "shortlist-b".to_owned()]);
        let error = validate_batch_signals(
            &candidates,
            vec![GuidanceSignal {
                candidate_id: "not-in-shortlist".to_owned(),
                channel: "playcount".to_owned(),
                scope: GuidanceScope::Global,
                score: 1.0,
                confidence: 1.0,
                rationale: None,
                observed_at: None,
                observation: None,
            }],
        )
        .unwrap_err();
        assert!(error.contains("outside the score batch"));
    }

    #[test]
    fn aggregation_combines_weighted_channels_with_a_stable_cap() {
        let signals = vec![
            ProviderSignal {
                explanations: Vec::new(),
                provider_id: "lastfm-guidance".to_owned(),
                signal: GuidanceSignal {
                    candidate_id: "bliss-row-2".to_owned(),
                    channel: "lastfm_artist".to_owned(),
                    scope: GuidanceScope::Global,
                    score: 0.5,
                    confidence: 1.0,
                    rationale: None,
                    observed_at: None,
                    observation: None,
                },
            },
            ProviderSignal {
                explanations: Vec::new(),
                provider_id: "lastfm-guidance".to_owned(),
                signal: GuidanceSignal {
                    candidate_id: "bliss-row-2".to_owned(),
                    channel: "lastfm_track".to_owned(),
                    scope: GuidanceScope::Global,
                    score: 1.0,
                    confidence: 0.5,
                    rationale: None,
                    observed_at: None,
                    observation: None,
                },
            },
        ];
        let weights = GuidanceWeights::from_policy(&[
            crate::GuidancePolicyEntry {
                provider_id: "lastfm-guidance".to_owned(),
                channel: "lastfm_track".to_owned(),
                weight: 0.8,
                target_percent: None,
            },
            crate::GuidancePolicyEntry {
                provider_id: "lastfm-guidance".to_owned(),
                channel: "lastfm_artist".to_owned(),
                weight: 0.4,
                target_percent: None,
            },
        ]);
        let index = BTreeMap::from([("bliss-row-2".to_owned(), 2_usize)]);
        let batch = aggregate_batch(signals, &weights, &index);
        assert_eq!(batch.observed, 2);
        assert_eq!(batch.applied, 2);
        assert!((batch.adjustment_by_candidate[&2] - 0.6).abs() < f64::EPSILON);
        let contributions = batch
            .contributions_by_candidate
            .get(&2)
            .expect("applied guidance is retained for result provenance");
        assert_eq!(contributions.len(), 2);
        assert_eq!(contributions[0].provider_id, "lastfm-guidance");
        assert_eq!(contributions[0].channel, "lastfm_artist");
        assert!((contributions[0].contribution - 0.2).abs() < f64::EPSILON);
        assert_eq!(contributions[1].channel, "lastfm_track");
        assert!((contributions[1].contribution - 0.4).abs() < f64::EPSILON);
    }

    #[test]
    fn provider_declared_signal_families_bound_overlapping_observations() {
        let make = |channel: &str, family: Option<&str>, score: f64| ProviderSignal {
            explanations: Vec::new(),
            provider_id: "example-provider".to_owned(),
            signal: GuidanceSignal {
                candidate_id: "candidate".to_owned(),
                channel: channel.to_owned(),
                scope: GuidanceScope::Global,
                score,
                confidence: 1.0,
                rationale: None,
                observed_at: None,
                observation: family.map(|family| serde_json::json!({"guidance_family_v1":family})),
            },
        };
        let weights = GuidanceWeights::from_policy(&["track", "album", "artist"].map(|channel| {
            GuidancePolicyEntry {
                provider_id: "example-provider".to_owned(),
                channel: channel.to_owned(),
                weight: 0.8,
                target_percent: None,
            }
        }));
        let index = BTreeMap::from([("candidate".to_owned(), 0)]);
        let single = aggregate_batch(
            vec![make("track", Some("listening"), 0.5)],
            &weights,
            &index,
        );
        assert!((single.adjustment_by_candidate[&0] - 0.4).abs() < 1e-12);
        let batch = aggregate_batch(
            vec![
                make("track", Some("listening"), 1.0),
                make("album", Some("listening"), 1.0),
                make("artist", Some("listening"), -1.0),
            ],
            &weights,
            &index,
        );
        assert!((batch.adjustment_by_candidate[&0] - 1.0 / 3.0).abs() < 1e-12);
        let reported: f64 = batch.contributions_by_candidate[&0]
            .iter()
            .map(|entry| entry.contribution)
            .sum();
        assert!((reported - batch.adjustment_by_candidate[&0]).abs() < 1e-12);
        let unrelated = aggregate_batch(
            vec![make("track", None, 0.2), make("album", None, 0.2)],
            &weights,
            &index,
        );
        assert!((unrelated.adjustment_by_candidate[&0] - 0.32).abs() < 1e-12);
        let target_weights = GuidanceWeights::from_policy(&[
            GuidancePolicyEntry {
                provider_id: "example-provider".to_owned(),
                channel: "track".to_owned(),
                weight: 0.8,
                target_percent: None,
            },
            GuidancePolicyEntry {
                provider_id: "example-provider".to_owned(),
                channel: "album".to_owned(),
                weight: 1.0,
                target_percent: Some(75),
            },
        ]);
        let target_batch = aggregate_batch(
            vec![
                make("track", Some("listening"), 0.5),
                make("album", Some("listening"), 0.1),
            ],
            &target_weights,
            &index,
        );
        let track = target_batch.contributions_by_candidate[&0]
            .iter()
            .find(|item| item.channel == "track")
            .unwrap();
        assert!(
            (track.contribution - 0.4).abs() < 1e-12,
            "target-share policies must not dilute bounded family members"
        );
    }

    #[test]
    fn target_share_weights_promote_supported_candidates_from_the_same_bliss_pool() {
        let weights = GuidanceWeights::from_policy(&[crate::GuidancePolicyEntry {
            provider_id: "lastfm-guidance".to_owned(),
            channel: "lastfm_track".to_owned(),
            weight: 1.0,
            target_percent: Some(75),
        }]);
        let contributions = BTreeMap::from([(
            2_usize,
            vec![AppliedGuidanceContribution {
                explanations: Vec::new(),
                provider_id: "lastfm-guidance".to_owned(),
                channel: "lastfm_track".to_owned(),
                scope: GuidanceScope::Global,
                signal_score: 1.0,
                confidence: 1.0,
                policy_weight: 1.0,
                contribution: 1.0,
                rationale: None,
            }],
        )]);

        let candidate_weights = weights.target_share_weights(&[1, 2, 3, 4], &contributions);

        assert!(candidate_weights[&2] > 1.0);
        assert_eq!(candidate_weights[&1], 1.0);
        assert_eq!(candidate_weights[&3], 1.0);
        assert_eq!(candidate_weights[&4], 1.0);
    }

    #[test]
    fn zero_target_does_not_change_the_bliss_order_weight() {
        let weights = GuidanceWeights::from_policy(&[crate::GuidancePolicyEntry {
            provider_id: "lastfm-guidance".to_owned(),
            channel: "lastfm_track".to_owned(),
            weight: 1.0,
            target_percent: Some(0),
        }]);
        let contributions = BTreeMap::from([(
            2_usize,
            vec![AppliedGuidanceContribution {
                explanations: Vec::new(),
                provider_id: "lastfm-guidance".to_owned(),
                channel: "lastfm_track".to_owned(),
                scope: GuidanceScope::Global,
                signal_score: 1.0,
                confidence: 1.0,
                policy_weight: 1.0,
                contribution: 1.0,
                rationale: None,
            }],
        )]);

        assert_eq!(
            weights.target_share_weights(&[1, 2], &contributions),
            BTreeMap::from([(1, 1.0), (2, 1.0)])
        );
    }

    #[test]
    fn target_share_diagnostics_explain_supported_candidates_and_multiplier() {
        let weights = GuidanceWeights::from_policy(&[crate::GuidancePolicyEntry {
            provider_id: "lastfm-guidance".to_owned(),
            channel: "lastfm_artist".to_owned(),
            weight: 1.0,
            target_percent: Some(75),
        }]);
        let contributions = BTreeMap::from([(
            2_usize,
            vec![AppliedGuidanceContribution {
                explanations: Vec::new(),
                provider_id: "lastfm-guidance".to_owned(),
                channel: "lastfm_artist".to_owned(),
                scope: GuidanceScope::Global,
                signal_score: 1.0,
                confidence: 1.0,
                policy_weight: 1.0,
                contribution: 1.0,
                rationale: None,
            }],
        )]);

        let diagnostics = weights.target_share_diagnostics(&[1, 2, 3], &contributions);

        assert_eq!(diagnostics.len(), 1);
        assert_eq!(diagnostics[0].provider_id, "lastfm-guidance");
        assert_eq!(diagnostics[0].channel, "lastfm_artist");
        assert_eq!(diagnostics[0].target_percent, 75);
        assert_eq!(diagnostics[0].supported_candidate_count, 1);
        assert!(diagnostics[0].multiplier > 1.0);
    }

    #[test]
    fn aggregation_uses_provider_and_channel_as_the_policy_key() {
        let signals = vec![ProviderSignal {
            explanations: Vec::new(),
            provider_id: "future-provider".to_owned(),
            signal: GuidanceSignal {
                candidate_id: "bliss-row-2".to_owned(),
                channel: "preference".to_owned(),
                scope: GuidanceScope::Global,
                score: 1.0,
                confidence: 1.0,
                rationale: None,
                observed_at: None,
                observation: None,
            },
        }];
        let weights = GuidanceWeights::from_policy(&[crate::GuidancePolicyEntry {
            provider_id: "future-provider".to_owned(),
            channel: "preference".to_owned(),
            weight: 0.5,
            target_percent: None,
        }]);
        let index = BTreeMap::from([("bliss-row-2".to_owned(), 2_usize)]);

        let batch = aggregate_batch(signals, &weights, &index);

        assert!((batch.adjustment_by_candidate[&2] - 0.5).abs() < f64::EPSILON);
    }

    #[test]
    fn refreshes_prepared_diagnostic_with_final_score_counts() {
        let mut diagnostics = vec![AddonDiagnostic {
            configured_id: "lastfm-guidance".to_owned(),
            provider_id: Some("lastfm-guidance".to_owned()),
            state: "prepared",
            message: None,
            prepared: true,
            score_batches: 0,
            returned_signals: 0,
            accepted_signals: 0,
            log_events_v1: Vec::new(),
        }];

        refresh_prepared_diagnostic(&mut diagnostics, "lastfm-guidance", 3, 12, 10, &[]);

        assert_eq!(diagnostics.len(), 1);
        assert_eq!(diagnostics[0].score_batches, 3);
        assert_eq!(diagnostics[0].returned_signals, 12);
        assert_eq!(diagnostics[0].accepted_signals, 10);
    }
}
