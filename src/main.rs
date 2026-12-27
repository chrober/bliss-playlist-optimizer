// SPDX-License-Identifier: GPL-3.0-only

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use bincode::Options;
use bliss_mixer_core::database::{BlissDatabase, SUPPORTED_SCHEMA_IDENTITY};
use bliss_mixer_core::repeat_identity::{
    artist_repeat_keys, ArtistIdentitySet, ArtistRepeatMode, TrackIdentitySnapshot,
};
#[cfg(test)]
use bliss_mixer_core::scoring::adaptive_distance;
use bliss_mixer_core::scoring::{
    score_adaptive_sequence, select_adaptive_matrix, AdaptiveAlgorithm,
};
use bliss_mixer_core::{FeatureVector, FEATURE_COUNT};
use bliss_playlist_guidance_spi::policy::GuidancePolicyEntry;
use ndarray::Array2;
use rand::{rngs::StdRng, Rng, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use bliss_playlist_optimizer::{bridge, multi_gap, preview, route, semantic};
mod guidance;

const PROGRAM: &str = "bliss-playlist-optimizer";
const VERSION: &str = env!("CARGO_PKG_VERSION");
const REQUEST_SCHEMA: &str = include_str!("../schemas/optimizer-request-v1.schema.json");
const SEMANTIC_SCHEMA: &str = include_str!("../schemas/semantic-evidence-v1.schema.json");
const LOCAL_CANDIDATE_INVENTORY_SCHEMA: &str =
    include_str!("../schemas/lms-local-candidate-inventory-v1.schema.json");
const DEFAULT_RETAINED_CANDIDATES: usize = 5;
const EXACT_COUNT_BEAM_WIDTH: usize = 64;
// Mirrors BlissMixer's Last.fm candidate-pool multiplier while keeping the
// discovery batch bounded for large libraries. The optimizer still ranks this
// entire batch by Bliss relevance before optional guidance can influence it.
const TARGET_GUIDANCE_DISCOVERY_MULTIPLIER: usize = 10;
const MAX_TARGET_GUIDANCE_DISCOVERY_CANDIDATES: usize = 4_096;
const LIBRARY_CACHE_VERSION: u8 = 5;
const MAX_LIBRARY_CACHE_BYTES: u64 = 512 * 1024 * 1024;
const LIBRARY_CACHE_MAGIC: &[u8] = b"bliss-playlist-optimizer-library-cache-v5\n";
#[derive(Clone, Copy)]
struct DestinationSearchEffort {
    name: &'static str,
    candidate_limit: usize,
    beam_width: usize,
    shortlist_limit: usize,
}

fn destination_search_effort(value: Option<&str>) -> DestinationSearchEffort {
    match value.unwrap_or("balanced") {
        "fast" => DestinationSearchEffort {
            name: "fast",
            candidate_limit: 6,
            beam_width: 32,
            shortlist_limit: 128,
        },
        "thorough" => DestinationSearchEffort {
            name: "thorough",
            candidate_limit: 16,
            beam_width: 192,
            shortlist_limit: 512,
        },
        _ => DestinationSearchEffort {
            name: "balanced",
            candidate_limit: 8,
            beam_width: 64,
            shortlist_limit: 256,
        },
    }
}

#[derive(Debug, Deserialize)]
struct Request {
    job_id: String,
    artifacts: Artifacts,
    #[serde(default)]
    history_tracks: Vec<SourceTrack>,
    source_tracks: Vec<SourceTrack>,
    scoring: Scoring,
    #[serde(default)]
    selection: SelectionSettings,
    #[serde(default)]
    candidate_policy: CandidatePolicySettings,
    route: RouteSettings,
    repeat_windows: RepeatWindows,
    extension: ExtensionSettings,
    semantic_evidence: Artifact,
    #[serde(default)]
    guidance_addons: Vec<GuidanceAddonConfig>,
    #[serde(default)]
    guidance_policy: Vec<GuidancePolicyEntry>,
}

#[derive(Clone, Debug, Deserialize)]
struct GuidanceAddonConfig {
    /// Stable provider identifier reported by the addon's manifest.
    id: String,
    #[serde(default = "default_guidance_spi_version")]
    spi_version: u16,
    /// Trusted executable path. Runtime integrations must not accept this
    /// value from an untrusted request file.
    program: String,
    #[serde(default)]
    args: Vec<String>,
    #[serde(default)]
    options: Value,
    /// Plugin-owned, hash-bound provider inputs. They are never populated
    /// from user-facing job controls.
    #[serde(default)]
    artifacts: Vec<bliss_playlist_guidance_spi::ArtifactDescriptor>,
    /// Plugin-owned read-only resources, such as Lyrion's persist.db.
    #[serde(default, deserialize_with = "deserialize_legacy_guidance_resources")]
    resources: Vec<bliss_playlist_guidance_spi::ResourceDescriptor>,
    #[serde(default)]
    resources_v3: Option<Vec<bliss_playlist_guidance_spi::V3ResourceDescriptor>>,
    #[serde(default)]
    timeout_ms: Option<u64>,
}

fn deserialize_legacy_guidance_resources<'de, D>(
    deserializer: D,
) -> Result<Vec<bliss_playlist_guidance_spi::ResourceDescriptor>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::Error;
    let values = Vec::<Value>::deserialize(deserializer)?;
    values
        .into_iter()
        .map(|value| {
            if value.get("consistency").is_some() {
                return Err(D::Error::custom(
                    "v3 resource consistency requires resources_v3",
                ));
            }
            serde_json::from_value(value).map_err(D::Error::custom)
        })
        .collect()
}

fn default_guidance_spi_version() -> u16 {
    2
}

#[derive(Clone, Debug, Default, Deserialize)]
struct CandidatePolicySettings {
    #[serde(default)]
    genre: GenrePolicySettings,
}

#[derive(Clone, Debug, Default, Deserialize)]
struct GenrePolicySettings {
    #[serde(default)]
    restrict_genres: bool,
    #[serde(default)]
    exclude_christmas: bool,
    #[serde(default)]
    genre_groups: Vec<Vec<String>>,
    #[serde(default)]
    match_all_genres: bool,
    #[serde(default)]
    use_track_genre: bool,
}

#[derive(Debug, Deserialize)]
struct Artifacts {
    database: Artifact,
    learned_matrix: Option<Artifact>,
    local_candidate_inventory: Option<Artifact>,
    candidate_identities: Option<Artifact>,
    track_identities: Option<Artifact>,
}

#[derive(Debug, Deserialize)]
struct Artifact {
    path: String,
    sha256: Option<String>,
    schema_identity: Option<String>,
    cache_identity: Option<String>,
}

#[derive(Debug, Deserialize)]
struct LocalCandidateInventory {
    schema_identity: String,
    database_cache_identity: String,
    allowed_row_ids: Vec<u64>,
}

#[derive(Debug, Deserialize)]
struct CandidateIdentityInventory {
    schema_identity: String,
    database_cache_identity: String,
    candidates: Vec<CandidateIdentity>,
}

#[derive(Clone, Debug, Deserialize)]
struct CandidateIdentity {
    candidate_id: String,
    row_id: u64,
    #[serde(default)]
    duration_ms: Option<u64>,
    #[serde(default)]
    lms_urlmd5: Option<String>,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    artist: Option<String>,
    #[serde(default)]
    album: Option<String>,
    #[serde(default)]
    recording_mbid: Option<String>,
    #[serde(default)]
    artist_mbid: Option<String>,
    #[serde(default)]
    artist_mbids: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct SourceTrack {
    id: String,
    database_file: Option<String>,
    title: Option<String>,
    artist: Option<String>,
    album: Option<String>,
    recording_mbid: Option<String>,
    #[serde(default)]
    artist_mbids: Vec<String>,
    #[serde(default)]
    artist_identity_keys: Vec<String>,
    #[serde(default)]
    primary_artist_identity_key: Option<String>,
}

#[derive(Debug, Deserialize)]
struct Scoring {
    algorithm: String,
    adaptive: Option<AdaptiveSettings>,
    feature_weights: Option<Vec<f32>>,
}

#[derive(Debug, Deserialize)]
struct AdaptiveSettings {
    seed_limit: usize,
    learned_percent: u16,
}

#[derive(Clone, Copy, Debug, Deserialize)]
struct SelectionSettings {
    variation_percent: u8,
    generation_seed: u64,
}

impl Default for SelectionSettings {
    fn default() -> Self {
        Self {
            variation_percent: 0,
            generation_seed: 20_260_721,
        }
    }
}

#[derive(Debug, Deserialize)]
struct RouteSettings {
    ordering_policy: String,
    objective: String,
    start_track_id: Option<String>,
    destination_track_id: Option<String>,
    #[serde(default)]
    destination_track_ids: Vec<String>,
    rejoin_track_id: Option<String>,
    search: SearchSettings,
}

#[derive(Debug, Deserialize)]
struct SearchSettings {
    deterministic_seed: u64,
    restart_count: usize,
    time_budget_ms: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct RepeatWindows {
    artist: usize,
    album: usize,
    track: usize,
    #[serde(default)]
    artist_identity_mode: ArtistRepeatMode,
}

#[derive(Debug, Deserialize)]
struct ExtensionSettings {
    mode: String,
    satisfy_repeat_windows: Option<bool>,
    smooth_transitions: Option<bool>,
    destination_mode: Option<String>,
    search_effort: Option<String>,
    additional_track_count: Option<usize>,
    target_track_count: Option<usize>,
    duration_target: Option<DurationTargetRequest>,
    allow_opening_track: Option<bool>,
    allow_closing_track: Option<bool>,
    candidate_limit: Option<usize>,
    max_tracks_per_gap: Option<usize>,
    tracks_per_gap: Option<usize>,
    gap_context_mode: Option<String>,
    min_added_tracks: Option<usize>,
    max_added_tracks: Option<usize>,
    trigger_percentile: Option<f64>,
    direct_transition_caution: Option<String>,
    shortlist_limit: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct DurationTargetRequest {
    source_ms: u64,
    minimum_ms: u64,
    maximum_ms: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DestinationRepeatRequirement {
    artist: usize,
    album: usize,
    track: usize,
}

impl DestinationRepeatRequirement {
    fn minimum(self) -> usize {
        self.artist.max(self.album).max(self.track)
    }

    fn explanation(self, windows: &RepeatWindows) -> String {
        let mut constraints = Vec::new();
        if self.artist > 0 {
            constraints.push(format!(
                "artist window {} requires {}",
                windows.artist, self.artist
            ));
        }
        if self.album > 0 {
            constraints.push(format!(
                "album window {} requires {}",
                windows.album, self.album
            ));
        }
        if self.track > 0 {
            constraints.push(format!(
                "track window {} requires {}",
                windows.track, self.track
            ));
        }
        constraints.join("; ")
    }
}

fn request_artist_repeat_keys(track: &SourceTrack, mode: ArtistRepeatMode) -> Vec<String> {
    let identity =
        if track.artist_identity_keys.is_empty() && track.primary_artist_identity_key.is_none() {
            ArtistIdentitySet::legacy(track.artist.as_deref().unwrap_or_default())
        } else {
            ArtistIdentitySet {
                shared_keys: track.artist_identity_keys.clone(),
                primary_key: track.primary_artist_identity_key.clone(),
                legacy_credit: track.artist.clone().unwrap_or_default(),
            }
        };
    artist_repeat_keys(&identity, mode)
}

fn minimum_intermediates_after_conflict(
    prefix_position: usize,
    prefix_len: usize,
    window: usize,
) -> usize {
    window
        .saturating_add(1)
        .saturating_sub(prefix_len.saturating_sub(prefix_position))
}

fn destination_repeat_requirement(
    history: &[SourceTrack],
    route_prefix: &[SourceTrack],
    destination: &SourceTrack,
    windows: &RepeatWindows,
) -> DestinationRepeatRequirement {
    let prefix_len = history.len() + route_prefix.len();
    let destination_artist_keys =
        request_artist_repeat_keys(destination, windows.artist_identity_mode);
    let destination_album = destination
        .album
        .as_deref()
        .map(repeat_key)
        .unwrap_or_default();
    let destination_file = destination
        .database_file
        .as_deref()
        .filter(|file| !file.is_empty());

    let mut requirement = DestinationRepeatRequirement::default();
    for (position, previous) in history.iter().chain(route_prefix).enumerate() {
        let required = |window| minimum_intermediates_after_conflict(position, prefix_len, window);
        if windows.artist > 0 {
            let previous_artist_keys =
                request_artist_repeat_keys(previous, windows.artist_identity_mode);
            if !destination_artist_keys.is_empty()
                && destination_artist_keys
                    .iter()
                    .any(|key| previous_artist_keys.contains(key))
            {
                requirement.artist = requirement.artist.max(required(windows.artist));
            }
        }
        if windows.album > 0
            && !destination_album.is_empty()
            && previous
                .album
                .as_deref()
                .is_some_and(|album| repeat_key(album) == destination_album)
        {
            requirement.album = requirement.album.max(required(windows.album));
        }
        if windows.track > 0
            && ((!destination.id.is_empty() && previous.id == destination.id)
                || destination_file
                    .is_some_and(|file| previous.database_file.as_deref() == Some(file)))
        {
            requirement.track = requirement.track.max(required(windows.track));
        }
    }
    requirement
}

fn preflight_destination_repeat_budget(request: &Request) -> Result<(), CommandFailure> {
    if request.extension.mode != "destination_route" {
        return Ok(());
    }
    let Some(start_id) = request.route.start_track_id.as_deref() else {
        return Ok(());
    };
    let Some(destination_id) = request.route.destination_track_id.as_deref() else {
        return Ok(());
    };
    let Some(start_position) = request
        .source_tracks
        .iter()
        .position(|track| track.id == start_id)
    else {
        return Ok(());
    };
    let Some(destination_position) = request
        .source_tracks
        .iter()
        .position(|track| track.id == destination_id)
    else {
        return Ok(());
    };
    if start_position + 1 != destination_position {
        return Ok(());
    }

    let destination_count = request.route.destination_track_ids.len().max(1);
    let destination_end = destination_position.saturating_add(destination_count);
    if destination_end > request.source_tracks.len()
        || (!request.route.destination_track_ids.is_empty()
            && !request
                .route
                .destination_track_ids
                .iter()
                .zip(&request.source_tracks[destination_position..destination_end])
                .all(|(id, track)| id == &track.id))
    {
        return Ok(());
    }
    let destination_block = &request.source_tracks[destination_position..destination_end];
    let rejoin_requirement = if let Some(rejoin_id) = request.route.rejoin_track_id.as_deref() {
        let Some(rejoin_position) = request
            .source_tracks
            .iter()
            .position(|track| track.id == rejoin_id)
        else {
            return Ok(());
        };
        if rejoin_position != destination_end
            || rejoin_position + 1 != request.source_tracks.len()
            || (!request.route.destination_track_ids.is_empty()
                && !request
                    .route
                    .destination_track_ids
                    .iter()
                    .zip(&request.source_tracks[destination_position..rejoin_position])
                    .all(|(id, track)| id == &track.id))
        {
            return Ok(());
        }
        destination_block
            .iter()
            .enumerate()
            .map(|(i, track)| {
                destination_repeat_requirement(
                    &[],
                    std::slice::from_ref(track),
                    &request.source_tracks[rejoin_position],
                    &request.repeat_windows,
                )
                .minimum()
                .saturating_sub(destination_count - 1 - i)
            })
            .max()
            .unwrap_or(0)
    } else {
        if destination_end != request.source_tracks.len() {
            return Ok(());
        }
        0
    };

    let (requirement, outward_minimum) = destination_block
        .iter()
        .enumerate()
        .map(|(i, track)| {
            let requirement = destination_repeat_requirement(
                &request.history_tracks,
                &request.source_tracks[..destination_position],
                track,
                &request.repeat_windows,
            );
            let adjusted = DestinationRepeatRequirement {
                artist: requirement.artist.saturating_sub(i),
                album: requirement.album.saturating_sub(i),
                track: requirement.track.saturating_sub(i),
            };
            (adjusted, adjusted.minimum())
        })
        .max_by_key(|(_, minimum)| *minimum)
        .expect("destination block is non-empty");
    let (available, budget_label) =
        if request.extension.destination_mode.as_deref() == Some("exact") {
            (
                request.extension.additional_track_count.unwrap_or(0),
                "configured exact count",
            )
        } else {
            (
                request.extension.max_added_tracks.unwrap_or(0),
                "configured maximum",
            )
        };
    let minimum = outward_minimum.saturating_add(rejoin_requirement);
    if minimum > available {
        let outward = requirement.explanation(&request.repeat_windows);
        let explanation = if rejoin_requirement > 0 && outward.is_empty() {
            format!("return boundary requires {rejoin_requirement}")
        } else if rejoin_requirement > 0 {
            format!(
                "outward: {}; return boundary requires {}",
                outward, rejoin_requirement
            )
        } else {
            outward
        };
        return Err(CommandFailure::new(
            "DESTINATION_ROUTE_BUDGET_UNSATISFIABLE",
            format!(
                "destination repeat constraints require at least {} intermediate tracks ({}); {budget_label} is {available}",
                minimum,
                explanation,
            ),
        ));
    }
    Ok(())
}

fn preflight_fixed_gap_repeat_budget(request: &Request) -> Result<(), CommandFailure> {
    if request.route.ordering_policy != "preserve_order" {
        return Ok(());
    }
    let (tracks_per_gap, fixed_gap) = match request.extension.mode.as_str() {
        "fixed_gap_count" => match request.extension.tracks_per_gap {
            Some(n) => (n, true),
            None => return Ok(()),
        },
        "exact_count" => (request.extension.max_tracks_per_gap.unwrap_or(1), false),
        _ => return Ok(()),
    };
    if !(1..=preview::MAX_EXACT_TRACKS_PER_GAP).contains(&tracks_per_gap) {
        return Ok(());
    }

    for right in 1..request.source_tracks.len() {
        for left in 0..right {
            let projected_distance = (right - left) * (tracks_per_gap + 1);
            let left_track = &request.source_tracks[left];
            let right_track = &request.source_tracks[right];
            let artist_conflict = request.repeat_windows.artist > 0
                && projected_distance <= request.repeat_windows.artist
                && {
                    let left_keys = request_artist_repeat_keys(
                        left_track,
                        request.repeat_windows.artist_identity_mode,
                    );
                    let right_keys = request_artist_repeat_keys(
                        right_track,
                        request.repeat_windows.artist_identity_mode,
                    );
                    !left_keys.is_empty() && left_keys.iter().any(|key| right_keys.contains(key))
                };
            let left_album = left_track
                .album
                .as_deref()
                .map(repeat_key)
                .unwrap_or_default();
            let right_album = right_track
                .album
                .as_deref()
                .map(repeat_key)
                .unwrap_or_default();
            let album_conflict = request.repeat_windows.album > 0
                && projected_distance <= request.repeat_windows.album
                && !right_album.is_empty()
                && left_album == right_album;
            let track_conflict = request.repeat_windows.track > 0
                && projected_distance <= request.repeat_windows.track
                && ((!left_track.id.is_empty() && left_track.id == right_track.id)
                    || left_track.database_file.as_ref().is_some_and(|file| {
                        !file.is_empty() && right_track.database_file.as_ref() == Some(file)
                    }));
            if artist_conflict || album_conflict || track_conflict {
                let kind = if artist_conflict {
                    "artist"
                } else if album_conflict {
                    "album"
                } else {
                    "track"
                };
                return Err(CommandFailure::new(
                    if fixed_gap { "FIXED_GAP_SOURCE_REPEAT_CONFLICT" } else { "EXACT_COUNT_SOURCE_REPEAT_CONFLICT" },
                    format!(
                        "source tracks {} and {} retain a {kind} repeat at maximum projected distance {projected_distance}; the configured {kind} window cannot be satisfied with at most {tracks_per_gap} bridges per gap",
                        left + 1,
                        right + 1,
                    ),
                ));
            }
        }
    }
    Ok(())
}
#[derive(Debug, Serialize)]
struct ValidationSummary {
    schema_version: u8,
    program: &'static str,
    version: &'static str,
    job_id: String,
    valid: bool,
    request_sha256: String,
    database_schema: &'static str,
    database_sha256: String,
    learned_matrix_sha256: Option<String>,
    track_identities_sha256: Option<String>,
    track_identities_state: &'static str,
    local_candidate_inventory_sha256: Option<String>,
    candidate_identities_sha256: Option<String>,
    local_candidate_track_count: Option<usize>,
    semantic_evidence_sha256: String,
    source_track_count: usize,
    #[serde(skip_serializing_if = "is_zero")]
    guidance_signal_count: usize,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    guidance_addon_diagnostics: Vec<guidance::AddonDiagnostic>,
}

struct TrackIdentityLoad {
    snapshot: Option<TrackIdentitySnapshot>,
    sha256: Option<String>,
    state: &'static str,
}

fn is_zero(value: &usize) -> bool {
    *value == 0
}

fn aggregate_destination_option_stats(
    options: &[preview::DestinationRouteOption],
    max_tracks_per_gap: usize,
) -> preview::ExactSearchStats {
    preview::ExactSearchStats {
        max_tracks_per_gap: max_tracks_per_gap.max(1),
        evaluated_states: options
            .iter()
            .map(|option| option.selection.stats.evaluated_states)
            .sum::<usize>()
            .max(1),
        retained_states: options
            .iter()
            .map(|option| option.selection.stats.retained_states)
            .sum::<usize>()
            .max(1),
        maximum_additions_found: options
            .iter()
            .map(|option| option.selection.stats.maximum_additions_found)
            .max()
            .unwrap_or(0),
        structural_upper_bound: options
            .first()
            .map(|option| option.selection.stats.structural_upper_bound)
            .unwrap_or(0),
    }
}

fn destination_route_outcome_reason(
    cautious_consensus: bool,
    selected_added_count: usize,
    searched_maximum: usize,
    quality_target_met: bool,
) -> Option<&'static str> {
    if cautious_consensus && selected_added_count == 0 && searched_maximum > 0 {
        Some("no-beneficial-bridge-over-direct")
    } else if !quality_target_met {
        Some("quality-target-not-reached")
    } else {
        None
    }
}

#[derive(Debug, Serialize)]
struct ScoringArtifact {
    schema_version: u8,
    artifact_kind: &'static str,
    program: &'static str,
    version: &'static str,
    core_api: &'static str,
    job_id: String,
    request_sha256: String,
    database_sha256: String,
    learned_matrix_sha256: String,
    semantic_evidence_sha256: String,
    algorithm_requested: String,
    learned_percent: u16,
    seed_limit: usize,
    parallel_execution: &'static str,
    source_track_ids: Vec<String>,
    legs: Vec<ContextualLeg>,
    transition_sum: f64,
    worst_transition: f64,
    objective: f64,
}

#[derive(Debug, Serialize)]
struct ContextualLeg {
    position: usize,
    seed_start: usize,
    seed_track_ids: Vec<String>,
    candidate_track_id: String,
    algorithm: String,
    distance: f64,
}

#[derive(Debug, Serialize)]
struct DestinationRouteQualityArtifact {
    primary_metric: &'static str,
    reference_model: &'static str,
    matrix_role: &'static str,
    matrix_sha256: String,
    model_selection: DestinationModelSelectionArtifact,
    secondary_models: Vec<DestinationSecondaryModelArtifact>,
    adjacent_legs: Vec<AdjacentTransitionArtifact>,
    adjacent_transition_sum: f64,
    adjacent_worst_transition: f64,
    adjacent_worst_percentile: f64,
}

#[derive(Debug, Serialize)]
struct DestinationSecondaryModelArtifact {
    matrix_role: &'static str,
    matrix_sha256: String,
    adjacent_legs: Vec<AdjacentTransitionArtifact>,
    adjacent_transition_sum: f64,
    adjacent_worst_transition: f64,
    adjacent_worst_percentile: f64,
}

#[derive(Clone, Debug, Serialize)]
struct DestinationModelSelectionArtifact {
    direct_transition_caution: String,
    model_disagreement_percentile: f64,
    disagreement_triggered_search: bool,
    policy: &'static str,
    selected_matrix_role: &'static str,
    adaptive_algorithm: Option<String>,
    adaptive_seed_track_ids: Vec<String>,
    adaptive_seed_limit: usize,
    configured_learned_percent: u16,
    adaptive_variance_failure: Option<String>,
    fallback_reason: Option<String>,
    direct_edge_models: Vec<DestinationDirectModelArtifact>,
}

#[derive(Clone, Debug, Serialize)]
struct DestinationDirectModelArtifact {
    matrix_role: &'static str,
    matrix_sha256: String,
    distance: f64,
    source_relative_percentile: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DestinationMatrixRole {
    AdaptiveContext,
    Learned,
    Static,
}

impl DestinationMatrixRole {
    fn as_str(self) -> &'static str {
        match self {
            Self::AdaptiveContext => "adaptive-context",
            Self::Learned => "learned-matrix",
            Self::Static => "static-weights",
        }
    }
}

const DESTINATION_MODEL_DISAGREEMENT_THRESHOLD: f64 = 0.25;
const DESTINATION_BEST_EFFORT_MINIMUM_IMPROVEMENT: f64 = 0.01;

fn destination_model_disagreement(
    governing_percentile: f64,
    secondary_percentiles: impl IntoIterator<Item = f64>,
) -> f64 {
    secondary_percentiles
        .into_iter()
        .map(|secondary| (governing_percentile - secondary).abs())
        .fold(0.0, f64::max)
}

fn cautious_disagreement_trigger(caution: &str, disagreement: f64) -> bool {
    caution == "cautious" && disagreement >= DESTINATION_MODEL_DISAGREEMENT_THRESHOLD
}

fn destination_bridge_meaningfully_improves_direct(
    direct_worst_percentile: f64,
    bridge_worst_percentile: f64,
) -> bool {
    bridge_worst_percentile <= direct_worst_percentile - DESTINATION_BEST_EFFORT_MINIMUM_IMPROVEMENT
}

#[derive(Clone, Debug)]
struct DestinationConsensusQuality {
    governing: AdjacentRouteQuality,
    worst_percentile: f64,
    percentile_sum: f64,
}

fn destination_best_effort_candidate_is_better(
    cautious_consensus: bool,
    candidate_count: usize,
    candidate: &DestinationConsensusQuality,
    incumbent_count: usize,
    incumbent: &DestinationConsensusQuality,
) -> bool {
    if cautious_consensus
        && incumbent_count == 0
        && candidate_count > 0
        && !destination_bridge_meaningfully_improves_direct(
            incumbent.worst_percentile,
            candidate.worst_percentile,
        )
    {
        return false;
    }
    candidate
        .worst_percentile
        .total_cmp(&incumbent.worst_percentile)
        .is_lt()
        || (candidate.worst_percentile == incumbent.worst_percentile
            && (candidate
                .percentile_sum
                .total_cmp(&incumbent.percentile_sum)
                .is_lt()
                || (candidate.percentile_sum == incumbent.percentile_sum
                    && (candidate
                        .governing
                        .worst_transition
                        .total_cmp(&incumbent.governing.worst_transition)
                        .is_lt()
                        || (candidate.governing.worst_transition
                            == incumbent.governing.worst_transition
                            && candidate_count < incumbent_count)))))
}

#[derive(Debug, Serialize)]
struct AdjacentTransitionArtifact {
    position: usize,
    left_track_id: String,
    right_track_id: String,
    distance: f64,
    source_relative_percentile: f64,
}

#[derive(Clone, Debug)]
struct AdjacentRouteQuality {
    legs: Vec<(usize, usize, f64, f64)>,
    transition_sum: f64,
    worst_transition: f64,
    worst_percentile: f64,
}

fn destination_block_ids(route: &RouteSettings) -> Vec<&str> {
    if route.destination_track_ids.is_empty() {
        route.destination_track_id.as_deref().into_iter().collect()
    } else {
        route
            .destination_track_ids
            .iter()
            .map(String::as_str)
            .collect()
    }
}

fn destination_boundary_edges(
    route: &[usize],
    start: usize,
    destination_first: usize,
    destination_last: usize,
    rejoin: Option<usize>,
) -> Result<Vec<(usize, usize)>, CommandFailure> {
    let position = |track| {
        route
            .iter()
            .position(|candidate| *candidate == track)
            .ok_or_else(|| {
                CommandFailure::new(
                    "DESTINATION_ROUTE_QUALITY_UNAVAILABLE",
                    "a locked destination-route anchor is absent from the selected route",
                )
            })
    };
    let start_position = position(start)?;
    let destination_first_position = position(destination_first)?;
    let destination_last_position = position(destination_last)?;
    if start_position >= destination_first_position
        || destination_first_position > destination_last_position
    {
        return Err(CommandFailure::new(
            "DESTINATION_ROUTE_QUALITY_UNAVAILABLE",
            "the immutable destination block is out of order in the selected route",
        ));
    }
    let mut edges = route[start_position..=destination_first_position]
        .windows(2)
        .map(|pair| (pair[0], pair[1]))
        .collect::<Vec<_>>();
    if let Some(rejoin) = rejoin {
        let rejoin_position = position(rejoin)?;
        if destination_last_position >= rejoin_position {
            return Err(CommandFailure::new(
                "DESTINATION_ROUTE_QUALITY_UNAVAILABLE",
                "the queue rejoin anchor does not follow the immutable destination block",
            ));
        }
        edges.extend(
            route[destination_last_position..=rejoin_position]
                .windows(2)
                .map(|pair| (pair[0], pair[1])),
        );
    }
    Ok(edges)
}
struct FixedMatrixDistanceIndex<'a> {
    tracks: &'a [route::RouteTrack],
    transformed: Vec<FeatureVector>,
    quadratic: Vec<f32>,
}

#[derive(Debug, Serialize)]
struct RouteArtifact {
    schema_version: u8,
    artifact_kind: &'static str,
    program: &'static str,
    version: &'static str,
    core_api: &'static str,
    job_id: String,
    request_sha256: String,
    database_sha256: String,
    learned_matrix_sha256: String,
    semantic_evidence_sha256: String,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    guidance_addon_diagnostics: Vec<guidance::AddonDiagnostic>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    guidance_reader_lifecycle: Vec<guidance::ReaderLifecycle>,
    #[serde(skip_serializing_if = "is_zero")]
    guidance_signal_count: usize,
    algorithm_requested: String,
    learned_percent: u16,
    seed_limit: usize,
    deterministic_seed: u64,
    restart_count: usize,
    parallel_execution: &'static str,
    search_tasks: usize,
    selected_strategy: &'static str,
    selected_track_ids: Vec<String>,
    primary: RouteCandidateArtifact,
    arc: RouteCandidateArtifact,
    repeat_validation: RepeatValidationArtifact,
    scoring_provenance: ScoringProvenanceArtifact,
    #[serde(skip_serializing_if = "Option::is_none")]
    performance: Option<PerformanceArtifact>,
}

#[derive(Debug, Serialize)]
struct RouteCandidateArtifact {
    strategy: &'static str,
    track_ids: Vec<String>,
    transition_sum: f64,
    worst_transition: f64,
    objective: f64,
    arc_error: f64,
}

#[derive(Debug, Serialize)]
struct RepeatValidationArtifact {
    valid: bool,
    track_window_satisfied_by_unique_membership: bool,
    violations: Vec<RepeatViolationArtifact>,
}

#[derive(Debug, Serialize)]
struct RepeatViolationArtifact {
    kind: &'static str,
    positions: [usize; 2],
}

#[derive(Debug, Serialize)]
struct BridgeAnalysisArtifact {
    schema_version: u8,
    artifact_kind: &'static str,
    program: &'static str,
    version: &'static str,
    core_api: &'static str,
    job_id: String,
    request_sha256: String,
    database_sha256: String,
    learned_matrix_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    local_candidate_inventory_sha256: Option<String>,
    semantic_evidence_sha256: String,
    algorithm_requested: String,
    ordering_policy: String,
    learned_percent: u16,
    seed_limit: usize,
    deterministic_seed: u64,
    restart_count: usize,
    parallel_execution: &'static str,
    selected_strategy: &'static str,
    source_track_ids: Vec<String>,
    selected_track_ids: Vec<String>,
    selected_route_objective: f64,
    usable_library_track_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    local_candidate_track_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    non_local_candidate_excluded_count: Option<usize>,
    eligible_candidate_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    genre_filter: Option<GenreFilterArtifact>,
    frozen_reference_count: usize,
    trigger_percentile: Option<f64>,
    max_leg_percentile: f64,
    max_detour_percentile: f64,
    retained_candidate_limit: usize,
    semantic_mode: String,
    provider_states: Vec<semantic::ProviderState>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    guidance_addon_diagnostics: Vec<guidance::AddonDiagnostic>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    guidance_reader_lifecycle: Vec<guidance::ReaderLifecycle>,
    #[serde(skip_serializing_if = "is_zero")]
    guidance_signal_count: usize,
    gaps: Vec<BridgeGapArtifact>,
    selection_preview: SelectionPreviewArtifact,
    scoring_provenance: ScoringProvenanceArtifact,
    #[serde(skip_serializing_if = "Option::is_none")]
    performance: Option<PerformanceArtifact>,
}

#[derive(Debug, Serialize)]
struct GenreFilterArtifact {
    restrict_genres: bool,
    exclude_christmas: bool,
    match_all_genres: bool,
    use_track_genre: bool,
    configured_group_count: usize,
    reference_track_count: usize,
    acceptable_genre_count: usize,
    genre_excluded_count: usize,
    christmas_excluded_count: usize,
}

struct CandidateGenreFilter {
    settings: GenrePolicySettings,
    prepared: bliss_mixer_core::genre::PreparedGenreFilter,
    acceptable_genres: HashSet<String>,
    reference_track_count: usize,
}

impl CandidateGenreFilter {
    fn prepare(
        settings: &GenrePolicySettings,
        library: &Library,
        source_library_indices: &[usize],
    ) -> Result<Self, CommandFailure> {
        let prepared = bliss_mixer_core::genre::PreparedGenreFilter::new(
            bliss_mixer_core::genre::GenreFilterSettings {
                restrict_genres: settings.restrict_genres,
                exclude_christmas: settings.exclude_christmas,
                genre_groups: settings.genre_groups.clone(),
                match_all_genres: settings.match_all_genres,
                use_track_genre: settings.use_track_genre,
            },
            library
                .metadata
                .iter()
                .flat_map(|metadata| metadata.genres.iter()),
        )
        .map_err(|error| CommandFailure::new("GENRE_POLICY_INVALID", error.to_string()))?;
        let acceptable_genres = prepared.acceptable_genres(
            source_library_indices
                .iter()
                .map(|index| &library.metadata(*index).genres),
        );
        Ok(Self {
            settings: settings.clone(),
            prepared,
            acceptable_genres,
            reference_track_count: source_library_indices.len(),
        })
    }

    fn active(&self) -> bool {
        self.settings.restrict_genres || self.settings.exclude_christmas
    }

    fn rejection_reason(
        &self,
        candidate_genres: &HashSet<String>,
    ) -> Option<bliss_mixer_core::genre::GenreRejection> {
        self.prepared
            .rejection_reason(candidate_genres, &self.acceptable_genres)
    }

    fn artifact(
        &self,
        genre_excluded_count: usize,
        christmas_excluded_count: usize,
    ) -> Option<GenreFilterArtifact> {
        self.active().then_some(GenreFilterArtifact {
            restrict_genres: self.settings.restrict_genres,
            exclude_christmas: self.settings.exclude_christmas,
            match_all_genres: self.settings.match_all_genres,
            use_track_genre: self.settings.use_track_genre,
            configured_group_count: self.settings.genre_groups.len(),
            reference_track_count: self.reference_track_count,
            acceptable_genre_count: self.acceptable_genres.len(),
            genre_excluded_count,
            christmas_excluded_count,
        })
    }
}

#[derive(Debug, Serialize)]
struct ScoringProvenanceArtifact {
    context_policy: &'static str,
    seed_policy: &'static str,
    configured_algorithm: String,
    configured_learned_percent: u16,
    effective_base_learned_percent: u16,
    learned_matrix_available: bool,
    base_matrix_sha256: String,
    fallback_policy: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    gap_context_mode: Option<&'static str>,
}

#[derive(Clone, Copy)]
struct ScoringProvenanceInput<'a> {
    context_policy: &'static str,
    seed_policy: &'static str,
    effective_base_learned_percent: u16,
    base_matrix_sha256: &'a str,
    gap_context_mode: Option<&'static str>,
}

fn build_scoring_provenance(
    request: &Request,
    validation: &ValidationSummary,
    input: ScoringProvenanceInput<'_>,
) -> ScoringProvenanceArtifact {
    let static_scoring = request.scoring.algorithm == "static";
    ScoringProvenanceArtifact {
        context_policy: if static_scoring {
            "fixed-static-weight-context"
        } else {
            input.context_policy
        },
        seed_policy: if static_scoring {
            "preceding context tracks averaged under one static matrix"
        } else {
            input.seed_policy
        },
        configured_algorithm: request.scoring.algorithm.clone(),
        configured_learned_percent: request
            .scoring
            .adaptive
            .as_ref()
            .map_or(0, |adaptive| adaptive.learned_percent),
        effective_base_learned_percent: if static_scoring {
            0
        } else {
            input.effective_base_learned_percent
        },
        learned_matrix_available: validation.learned_matrix_sha256.is_some(),
        base_matrix_sha256: input.base_matrix_sha256.to_owned(),
        fallback_policy: if static_scoring {
            "static feature weights are used directly; adaptive fallback is not applicable"
        } else {
            "two-or-more seeds use variance/blend; shorter contexts use learned matrix; absent learned matrix falls back to static weights"
        },
        gap_context_mode: input.gap_context_mode,
    }
}

#[derive(Debug, Serialize)]
struct PerformanceArtifact {
    total_ms: u64,
    database_cache: &'static str,
    stages: Vec<StageTimingArtifact>,
}

#[derive(Debug, Serialize)]
struct StageTimingArtifact {
    stage: &'static str,
    elapsed_ms: u64,
}

#[derive(Debug, Serialize)]
struct BridgeGapArtifact {
    position: usize,
    left_track_id: String,
    right_track_id: String,
    direct_distance: f64,
    direct_percentile: f64,
    triggering: Option<bool>,
    semantic_pool: semantic::SemanticPool,
    semantic_candidate_count: usize,
    semantic_excluded_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    shortlisted_candidate_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    acoustic_shortlist_excluded_count: Option<usize>,
    evaluated_candidate_count: usize,
    accepted_candidate_count: usize,
    repeat_rejected_count: usize,
    acoustic_rejected_count: usize,
    accepted_candidates: Vec<BridgeCandidateArtifact>,
}

#[derive(Debug, Serialize)]
struct BridgeCandidateArtifact {
    candidate_id: String,
    semantic_tier: semantic::SemanticTier,
    semantic_evidence: Vec<semantic::MatchedEvidence>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    guidance_contributions: Vec<guidance::AppliedGuidanceContribution>,
    left_distance: f64,
    right_distance: f64,
    left_percentile: f64,
    right_percentile: f64,
    max_percentile: f64,
    detour_percentile: f64,
}

#[derive(Debug, Serialize)]
struct AutomaticSelectionArtifact {
    mode: &'static str,
    processing_order: &'static str,
    max_added_tracks: usize,
    added_track_count: usize,
    original_subsequence_preserved: bool,
    unique_membership: bool,
    final_sequence: Vec<PreviewSequenceEntryArtifact>,
    decisions: Vec<PreviewDecisionArtifact>,
}

#[derive(Debug, Serialize)]
struct AutomaticImprovementSelectionArtifact {
    mode: &'static str,
    processing_order: &'static str,
    max_added_tracks: usize,
    added_track_count: usize,
    spacing_additions: usize,
    smoothing_additions: usize,
    original_subsequence_preserved: bool,
    unique_membership: bool,
    repeat_windows_satisfied: bool,
    minimum_spacing_selected: bool,
    addition_reasons: Vec<AutomaticImprovementAdditionReason>,
    final_sequence: Vec<PreviewSequenceEntryArtifact>,
    decisions: Vec<PreviewDecisionArtifact>,
}

#[derive(Debug, Serialize)]
struct AutomaticImprovementAdditionReason {
    candidate_id: String,
    reason: &'static str,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
enum SelectionPreviewArtifact {
    Automatic(AutomaticSelectionArtifact),
    AutomaticImprovement(AutomaticImprovementSelectionArtifact),
    Exact(Box<ExactSelectionArtifact>),
    FixedGapCount(Box<FixedGapCountSelectionArtifact>),
    RepeatWindowRepair(Box<RepeatWindowRepairSelectionArtifact>),
    FixedSourceExtension(FixedSourceExtensionSelectionArtifact),
}

#[derive(Debug, Serialize)]
struct FixedGapCountSelectionArtifact {
    mode: &'static str,
    processing_order: &'static str,
    source_track_count: usize,
    source_gap_count: usize,
    tracks_per_gap: usize,
    requested_added_tracks: usize,
    feasible: bool,
    added_track_count: usize,
    no_endpoint_tracks: bool,
    original_subsequence_preserved: bool,
    unique_membership: bool,
    every_gap_exact_count: bool,
    repeat_windows_satisfied: bool,
    final_sequence: Vec<PreviewSequenceEntryArtifact>,
    decisions: Vec<ExactPreviewDecisionArtifact>,
    search: ExactSearchArtifact,
}

#[derive(Debug, Serialize)]
struct RepeatWindowRepairSelectionArtifact {
    mode: &'static str,
    processing_order: &'static str,
    source_track_count: usize,
    source_gap_count: usize,
    max_added_tracks: usize,
    feasible: bool,
    added_track_count: usize,
    no_endpoint_tracks: bool,
    original_subsequence_preserved: bool,
    unique_membership: bool,
    repeat_windows_satisfied: bool,
    minimum_total_selected: bool,
    final_sequence: Vec<PreviewSequenceEntryArtifact>,
    decisions: Vec<ExactPreviewDecisionArtifact>,
    search: ExactSearchArtifact,
}

#[derive(Debug, Serialize)]
struct FixedSourceExtensionSelectionArtifact {
    mode: &'static str,
    processing_order: &'static str,
    target_track_count: usize,
    requested_added_tracks: usize,
    feasible: bool,
    added_track_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    duration_result: Option<DurationResultArtifact>,
    original_subsequence_preserved: bool,
    unique_membership: bool,
    relevance_reference_track_count: usize,
    relevance_summary: FixedSourceExtensionRelevanceSummaryArtifact,
    route_summary: FixedSourceExtensionRouteSummaryArtifact,
    #[serde(skip_serializing_if = "Option::is_none")]
    guidance_candidate_pool: Option<FixedSourceGuidanceCandidatePoolArtifact>,
    acceptance_proofs: FixedSourceExtensionAcceptanceProofsArtifact,
    final_sequence: Vec<PreviewSequenceEntryArtifact>,
    selected_additions: Vec<FixedSourceExtensionAdditionArtifact>,
}

#[derive(Debug, Serialize)]
struct DurationResultArtifact {
    source_ms: u64,
    minimum_ms: u64,
    maximum_ms: u64,
    actual_ms: u64,
}

fn checked_duration_result(
    target: &DurationTargetRequest,
    additions: &[usize],
    durations: &HashMap<usize, u64>,
) -> Result<DurationResultArtifact, CommandFailure> {
    let mut actual_ms = target.source_ms;
    for candidate in additions {
        let duration = durations
            .get(candidate)
            .copied()
            .filter(|value| *value > 0)
            .ok_or_else(|| {
                CommandFailure::new("DURATION_MISSING", "an addition has no valid duration")
            })?;
        actual_ms = actual_ms.checked_add(duration).ok_or_else(|| {
            CommandFailure::new("DURATION_OVERFLOW", "playlist duration overflowed")
        })?;
    }
    if actual_ms < target.minimum_ms || actual_ms > target.maximum_ms {
        return Err(CommandFailure::new(
            "DURATION_OUTSIDE_RANGE",
            "the result is outside the requested duration range",
        ));
    }
    Ok(DurationResultArtifact {
        source_ms: target.source_ms,
        minimum_ms: target.minimum_ms,
        maximum_ms: target.maximum_ms,
        actual_ms,
    })
}

#[derive(Debug, Serialize)]
struct FixedSourceExtensionRelevanceSummaryArtifact {
    minimum_distance: f64,
    mean_distance: f64,
    maximum_distance: f64,
}

#[derive(Debug, Serialize)]
struct FixedSourceExtensionRouteSummaryArtifact {
    strategy: &'static str,
    transition_sum: f64,
    worst_transition: f64,
    objective: f64,
    arc_error: f64,
}

#[derive(Debug, Serialize)]
struct FixedSourceExtensionAcceptanceProofsArtifact {
    exact_target_satisfied: bool,
    all_source_tracks_retained_once: bool,
    all_additions_from_local_inventory: bool,
    unique_membership: bool,
    artist_repeat_window_satisfied: bool,
    album_repeat_window_satisfied: bool,
    track_repeat_window_satisfied_by_unique_membership: bool,
}

#[derive(Debug, Serialize)]
struct FixedSourceExtensionAdditionArtifact {
    candidate_id: String,
    relevance_distance: f64,
    semantic_pool: semantic::SemanticPool,
    semantic_tier: semantic::SemanticTier,
    semantic_evidence: Vec<semantic::MatchedEvidence>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    guidance_contributions: Vec<guidance::AppliedGuidanceContribution>,
}

#[derive(Debug, PartialEq)]
struct FixedSourceExtensionAddition {
    candidate: usize,
    relevance_distance: f64,
    semantics: semantic::CandidateSemantics,
    guidance_contributions: Vec<guidance::AppliedGuidanceContribution>,
}

struct FixedSourceExtensionResult {
    final_route: Vec<usize>,
    additions: Vec<FixedSourceExtensionAddition>,
    selected_strategy: &'static str,
    route_metrics: route::RouteMetrics,
    guidance_candidate_pool: Option<FixedSourceGuidanceCandidatePoolArtifact>,
}

#[derive(Debug, Serialize)]
struct FixedSourceGuidanceCandidatePoolArtifact {
    bliss_ranked_candidate_count: usize,
    baseline_candidate_pool_count: usize,
    provider_scored_candidate_count: usize,
    selected_candidate_pool_count: usize,
    expanded_for_target_support: bool,
    target_channels: Vec<guidance::TargetShareDiagnostic>,
}

#[derive(Debug, PartialEq, Eq)]
struct FixedSourceGuidancePoolPlan {
    baseline_limit: usize,
    provider_scored_limit: usize,
    selection_limit: usize,
    expanded_for_target_support: bool,
}

fn fixed_source_guidance_pool_plan(
    maximum_requested: usize,
    shortlist_limit: usize,
    variation_percent: u8,
    weights: &guidance::GuidanceWeights,
    candidates: &[usize],
    contributions: &BTreeMap<usize, Vec<guidance::AppliedGuidanceContribution>>,
) -> FixedSourceGuidancePoolPlan {
    let guidance_enabled = weights.is_enabled();
    let mut baseline_limit = if variation_percent == 0 && !guidance_enabled {
        maximum_requested
    } else {
        maximum_requested.saturating_mul(TARGET_GUIDANCE_DISCOVERY_MULTIPLIER)
    }
    .min(shortlist_limit)
    .min(candidates.len());

    if !weights.has_target_shares() {
        return FixedSourceGuidancePoolPlan {
            baseline_limit,
            provider_scored_limit: baseline_limit,
            selection_limit: baseline_limit,
            expanded_for_target_support: false,
        };
    }

    // The caller-facing shortlist is the normal acoustic working set. Last.fm
    // target shares need a wider, but still finite, Bliss-ranked discovery
    // batch: otherwise an empty first 256 candidates makes a target inert.
    baseline_limit = baseline_limit
        .max(maximum_requested.saturating_mul(TARGET_GUIDANCE_DISCOVERY_MULTIPLIER))
        .min(candidates.len());
    let provider_scored_limit = baseline_limit
        .max(
            shortlist_limit
                .saturating_mul(TARGET_GUIDANCE_DISCOVERY_MULTIPLIER)
                .min(MAX_TARGET_GUIDANCE_DISCOVERY_CANDIDATES),
        )
        .min(candidates.len());
    let selection_limit = weights.target_share_minimum_pool_limit(
        &candidates[..provider_scored_limit],
        contributions,
        maximum_requested,
        baseline_limit,
    );
    FixedSourceGuidancePoolPlan {
        baseline_limit,
        provider_scored_limit,
        selection_limit,
        expanded_for_target_support: selection_limit > baseline_limit,
    }
}

/// Returns the relative draw weight for a varied fixed-source addition.
///
/// Target-share multipliers are derived from BlissMixer's DSTM-style rank
/// curve (top of the bounded Bliss pool is 1.0, bottom is 0.1). The varied
/// path must use that same curve. Using an absolute-rank exponential here
/// would make a supported candidate discovered hundreds of positions down the
/// intentionally expanded pool practically impossible to draw.
fn fixed_source_variation_candidate_weight(
    rank: usize,
    pool_size: usize,
    target_share_weight: f64,
    provider_adjustment: f64,
) -> f64 {
    let rank_fraction = if pool_size > 1 {
        rank as f64 / (pool_size - 1) as f64
    } else {
        0.0
    };
    let acoustic_weight = (-std::f64::consts::LN_10 * rank_fraction).exp();
    let provider_weight = (2.0 * provider_adjustment).exp();
    (acoustic_weight * provider_weight * target_share_weight).max(1e-12)
}

struct FixedSourceExtensionContext<'a> {
    tracks: &'a [route::RouteTrack],
    learned_matrix: &'a Array2<f32>,
    route_config: &'a route::SearchConfig,
    selection: SelectionSettings,
    shortlist_limit: usize,
    guidance: Option<FixedSourceGuidance<'a>>,
    duration_goal: Option<DurationGoal<'a>>,
    progress: &'a mut ProgressReporter,
}

struct DurationGoal<'a> {
    minimum_added_ms: u64,
    maximum_added_ms: u64,
    candidate_durations: &'a HashMap<usize, u64>,
}

struct FixedSourceGuidance<'a> {
    host: &'a mut guidance::GuidanceHost,
    job_id: &'a str,
    source_anchor_ids: Vec<String>,
    library: &'a Library,
    candidate_identities: &'a HashMap<usize, CandidateIdentity>,
    weights: &'a guidance::GuidanceWeights,
}

fn place_fixed_source_extension_additions_preserving_source_order(
    source_route: &[usize],
    additions: &[FixedSourceExtensionAddition],
    tracks: &[route::RouteTrack],
    learned_matrix: &Array2<f32>,
    route_config: &route::SearchConfig,
) -> Result<(Vec<usize>, route::RouteMetrics), CommandFailure> {
    let mut route = source_route.to_vec();

    for addition in additions {
        let candidate = addition.candidate;
        let mut best: Option<(usize, route::RouteMetrics, Vec<usize>)> = None;
        for position in 0..=route.len() {
            let mut proposed = route.clone();
            proposed.insert(position, candidate);
            let violations = route::repeat_violations(&proposed, tracks, route_config).len();
            let metrics = route::evaluate_adaptive_sequence(
                &proposed,
                tracks,
                learned_matrix,
                route_config.seed_limit,
                route_config.learned_percent,
            )
            .map_err(|error| {
                CommandFailure::new("FIXED_SOURCE_EXTENSION_ROUTE_FAILED", error.to_string())
            })?;
            let replace =
                best.as_ref()
                    .is_none_or(|(best_violations, best_metrics, best_route)| {
                        violations < *best_violations
                            || (violations == *best_violations
                                && (metrics.objective < best_metrics.objective
                                    || (metrics.objective == best_metrics.objective
                                        && proposed < *best_route)))
                    });
            if replace {
                best = Some((violations, metrics, proposed));
            }
        }
        let Some((_, _, next_route)) = best else {
            return Err(CommandFailure::new(
                "FIXED_SOURCE_EXTENSION_PRESERVE_ORDER_INFEASIBLE",
                "no insertion slot was available for a selected fixed-source extension addition",
            ));
        };
        route = next_route;
    }

    let violations = route::repeat_violations(&route, tracks, route_config);
    if !violations.is_empty() {
        return Err(CommandFailure::new(
            "FIXED_SOURCE_EXTENSION_PRESERVE_ORDER_INFEASIBLE",
            format!(
                "preserving source order still leaves {} repeat-window violation(s); increase the target size or relax repeat windows",
                violations.len()
            ),
        ));
    }

    let metrics = route::evaluate_adaptive_sequence(
        &route,
        tracks,
        learned_matrix,
        route_config.seed_limit,
        route_config.learned_percent,
    )
    .map_err(|error| {
        CommandFailure::new("FIXED_SOURCE_EXTENSION_ROUTE_FAILED", error.to_string())
    })?;
    Ok((route, metrics))
}

#[derive(Debug, Serialize)]
struct ExactSelectionArtifact {
    mode: &'static str,
    processing_order: &'static str,
    requested_added_tracks: usize,
    feasible: bool,
    added_track_count: usize,
    original_subsequence_preserved: Option<bool>,
    unique_membership: Option<bool>,
    final_sequence: Option<Vec<PreviewSequenceEntryArtifact>>,
    decisions: Vec<ExactPreviewDecisionArtifact>,
    #[serde(skip_serializing_if = "Option::is_none")]
    endpoint_policy: Option<EndpointPolicyArtifact>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    endpoint_decisions: Vec<EndpointDecisionArtifact>,
    #[serde(skip_serializing_if = "Option::is_none")]
    quality_target_met: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    achieved_max_leg_percentile: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    best_effort: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    best_effort_reason: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    route_quality: Option<DestinationRouteQualityArtifact>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    history_track_ids: Vec<String>,
    search: ExactSearchArtifact,
    infeasibility: Option<ExactInfeasibilityArtifact>,
}

#[derive(Debug, Serialize)]
struct EndpointPolicyArtifact {
    opening_enabled: bool,
    closing_enabled: bool,
    maximum_opening_tracks: usize,
    maximum_closing_tracks: usize,
}

#[derive(Debug, Serialize)]
struct EndpointDecisionArtifact {
    slot: &'static str,
    anchor_track_id: String,
    semantic_pool: semantic::SemanticPool,
    reason: preview::DecisionReason,
    selected_track: Option<EndpointCandidateArtifact>,
}

#[derive(Debug, Serialize)]
struct EndpointCandidateArtifact {
    candidate_id: String,
    semantic_tier: semantic::SemanticTier,
    semantic_evidence: Vec<semantic::MatchedEvidence>,
    distance: f64,
    percentile: f64,
}

#[derive(Debug, Serialize)]
struct ExactSearchArtifact {
    beam_width: usize,
    candidate_limit: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    search_effort: Option<&'static str>,
    max_tracks_per_gap: usize,
    evaluated_states: usize,
    retained_states: usize,
    maximum_additions_found: usize,
    structural_upper_bound: usize,
}

#[derive(Debug, Serialize)]
struct ExactInfeasibilityArtifact {
    code: &'static str,
    requested_added_tracks: usize,
    maximum_additions_found: usize,
    structural_upper_bound: usize,
}

#[derive(Debug, Serialize)]
struct ExactPreviewDecisionArtifact {
    original_position: usize,
    route_position: usize,
    left_track_id: String,
    right_track_id: String,
    direct_distance: f64,
    direct_percentile: f64,
    semantic_pool: semantic::SemanticPool,
    reason: preview::DecisionReason,
    selected_bridge: Option<BridgeCandidateArtifact>,
}

#[derive(Debug, Serialize)]
struct PreviewSequenceEntryArtifact {
    position: usize,
    kind: &'static str,
    track_id: String,
}

#[derive(Debug, Serialize)]
struct PreviewDecisionArtifact {
    original_position: usize,
    route_position: usize,
    left_track_id: String,
    right_track_id: String,
    direct_distance: f64,
    direct_percentile: f64,
    triggering: bool,
    semantic_pool: semantic::SemanticPool,
    reason: preview::DecisionReason,
    selected_bridge: Option<BridgeCandidateArtifact>,
}

#[derive(Clone, Deserialize, Serialize)]
struct LibraryMetadata {
    row_id: u64,
    file: String,
    title_key: String,
    genres: HashSet<String>,
}

#[derive(Clone, Deserialize, Serialize)]
struct Library {
    metadata: Vec<LibraryMetadata>,
    tracks: Vec<route::RouteTrack>,
}

impl Library {
    fn len(&self) -> usize {
        self.metadata.len()
    }

    fn is_consistent(&self) -> bool {
        self.metadata.len() == self.tracks.len()
    }

    fn metadata(&self, index: usize) -> &LibraryMetadata {
        &self.metadata[index]
    }

    fn track(&self, index: usize) -> &route::RouteTrack {
        &self.tracks[index]
    }
}

#[derive(Clone, Deserialize, Serialize)]
struct LibraryCache {
    format_version: u8,
    database_path: String,
    database_identity: String,
    database_sha256: String,
    library: Library,
}

struct RuntimeOptions {
    timings: bool,
    cache_dir: Option<PathBuf>,
    progress_path: Option<PathBuf>,
    validate_contracts: bool,
}

impl RuntimeOptions {
    fn disabled() -> Self {
        Self {
            timings: false,
            cache_dir: None,
            progress_path: None,
            validate_contracts: true,
        }
    }
}

#[derive(Serialize)]
struct ProgressArtifact<'a> {
    schema_version: u8,
    program: &'static str,
    version: &'static str,
    stage: &'a str,
    msg: &'a str,
    elapsed_seconds: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    current: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    total: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    percent: Option<f64>,
}

struct ProgressReporter {
    path: Option<PathBuf>,
    started: Instant,
}

struct ProgressHeartbeatUpdate {
    message: String,
    current: Option<usize>,
    total: Option<usize>,
}

impl ProgressReporter {
    fn new(path: Option<PathBuf>) -> Self {
        Self {
            path,
            started: Instant::now(),
        }
    }

    #[cfg(test)]
    fn disabled() -> Self {
        Self::new(None)
    }

    fn dynamic_heartbeat<F>(
        &self,
        stage: &'static str,
        interval: Duration,
        message: F,
    ) -> ProgressHeartbeat
    where
        F: Fn() -> String + Send + 'static,
    {
        self.dynamic_counted_heartbeat(stage, interval, move || ProgressHeartbeatUpdate {
            message: message(),
            current: None,
            total: None,
        })
    }

    fn dynamic_counted_heartbeat<F>(
        &self,
        stage: &'static str,
        interval: Duration,
        update: F,
    ) -> ProgressHeartbeat
    where
        F: Fn() -> ProgressHeartbeatUpdate + Send + 'static,
    {
        let Some(path) = self.path.clone() else {
            return ProgressHeartbeat::disabled();
        };
        let done = Arc::new(AtomicBool::new(false));
        let done_for_thread = Arc::clone(&done);
        let started = self.started;
        let handle = thread::spawn(move || {
            let mut reporter = ProgressReporter {
                path: Some(path),
                started,
            };
            while !done_for_thread.load(Ordering::Relaxed) {
                thread::sleep(interval);
                if done_for_thread.load(Ordering::Relaxed) {
                    break;
                }
                let update = update();
                reporter.update(stage, update.message, update.current, update.total);
            }
        });
        ProgressHeartbeat {
            done,
            handle: Some(handle),
        }
    }

    fn update(
        &mut self,
        stage: &'static str,
        msg: impl AsRef<str>,
        current: Option<usize>,
        total: Option<usize>,
    ) {
        let Some(path) = &self.path else {
            return;
        };
        let msg = msg.as_ref();

        let percent = match (current, total) {
            (Some(current), Some(total)) if total > 0 => {
                Some((current as f64 * 100.0) / total as f64)
            }
            _ => None,
        };
        let artifact = ProgressArtifact {
            schema_version: 1,
            program: PROGRAM,
            version: VERSION,
            stage,
            msg,
            elapsed_seconds: self.started.elapsed().as_secs(),
            current,
            total,
            percent,
        };
        let Ok(bytes) = serde_json::to_vec(&artifact) else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let temporary = path.with_extension(format!("tmp-{}", std::process::id()));
        if fs::write(&temporary, bytes).is_ok() && fs::rename(&temporary, path).is_err() {
            let _ = fs::remove_file(path);
            let _ = fs::rename(&temporary, path);
        }
    }
}

struct ProgressHeartbeat {
    done: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl ProgressHeartbeat {
    fn disabled() -> Self {
        Self {
            done: Arc::new(AtomicBool::new(true)),
            handle: None,
        }
    }
}

impl Drop for ProgressHeartbeat {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct RouteProgressSnapshot {
    phase: &'static str,
    completed_tasks: usize,
    total_tasks: usize,
    local_search_passes: usize,
}

#[derive(Clone, Copy, Debug)]
struct FixedGapProgressSnapshot {
    phase: multi_gap::FixedGapProgressPhase,
    gap: usize,
    total_gaps: usize,
    completed_gaps: usize,
    evaluated_states: usize,
    retained_states: usize,
    addition_budget: Option<usize>,
    maximum_addition_budget: Option<usize>,
    path_progress: Option<multi_gap::FixedGapPathProgress>,
}

impl FixedGapProgressSnapshot {
    fn update(self) -> ProgressHeartbeatUpdate {
        let message = match self.phase {
            multi_gap::FixedGapProgressPhase::Searching => {
                if let Some(path) = self.path_progress {
                    let budget = match (self.addition_budget, self.maximum_addition_budget) {
                        (Some(current), Some(maximum)) => {
                            format!("; addition budget {current}/{maximum}")
                        }
                        _ => String::new(),
                    };
                    format!(
                        "Searching source gap {} of {}{}; route state {}/{}; testing {} intermediates ({}/{}), layer {}/{}; {} path states evaluated, {} retained",
                        self.gap,
                        self.total_gaps,
                        budget,
                        path.route_state,
                        path.total_route_states,
                        path.requested_intermediates,
                        path.requested_intermediates,
                        path.max_intermediates,
                        path.completed_layers,
                        path.total_layers,
                        path.evaluated_states,
                        path.retained_states,
                    )
                } else {
                    let budget = match (self.addition_budget, self.maximum_addition_budget) {
                        (Some(current), Some(maximum)) => {
                            format!("; addition budget {current}/{maximum}")
                        }
                        _ => String::new(),
                    };
                    format!(
                        "Searching source gap {} of {}{}; {} completed; {} global route states retained",
                        self.gap,
                        self.total_gaps,
                        budget,
                        self.completed_gaps,
                        self.retained_states
                    )
                }
            }
            multi_gap::FixedGapProgressPhase::Completed => format!(
                "Completed source gap {} of {}; evaluated {} and retained {} global route states",
                self.gap, self.total_gaps, self.evaluated_states, self.retained_states
            ),
        };
        ProgressHeartbeatUpdate {
            message,
            current: Some(self.completed_gaps),
            total: Some(self.total_gaps),
        }
    }
}

impl Default for RouteProgressSnapshot {
    fn default() -> Self {
        Self {
            phase: "adaptive",
            completed_tasks: 0,
            total_tasks: 0,
            local_search_passes: 0,
        }
    }
}
#[derive(Default)]
struct StageTimings {
    stages: Vec<StageTimingArtifact>,
}

impl StageTimings {
    fn record(&mut self, stage: &'static str, elapsed: Duration) {
        self.stages.push(StageTimingArtifact {
            stage,
            elapsed_ms: elapsed.as_millis() as u64,
        });
    }

    fn finish(
        self,
        enabled: bool,
        started: Instant,
        database_cache: &'static str,
    ) -> Option<PerformanceArtifact> {
        enabled.then(|| PerformanceArtifact {
            total_ms: started.elapsed().as_millis() as u64,
            database_cache,
            stages: self.stages,
        })
    }
}

struct ValidatedRequest {
    summary: ValidationSummary,
    request: Request,
    learned_matrix: Option<Array2<f32>>,
    semantic_bundle: semantic::EvidenceBundle,
    library: Option<Library>,
    local_candidate_rows: Option<HashSet<u64>>,
    candidate_identities: HashMap<usize, CandidateIdentity>,
    database_cache: &'static str,
    guidance_host: guidance::GuidanceHost,
}

#[derive(Debug, Serialize)]
struct CommandFailure {
    schema_version: u8,
    valid: bool,
    code: &'static str,
    message: String,
}

impl CommandFailure {
    fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            schema_version: 1,
            valid: false,
            code,
            message: message.into(),
        }
    }
}

fn static_weight_matrix(request: &Request) -> Result<(Array2<f32>, String), CommandFailure> {
    let weights = request
        .scoring
        .feature_weights
        .clone()
        .unwrap_or_else(|| vec![1.0; FEATURE_COUNT]);
    if weights.len() != FEATURE_COUNT {
        return Err(CommandFailure::new(
            "STATIC_WEIGHTS_INVALID",
            format!(
                "scoring.feature_weights must contain {FEATURE_COUNT} values, got {}",
                weights.len()
            ),
        ));
    }
    if weights
        .iter()
        .any(|weight| !weight.is_finite() || *weight < 0.0)
    {
        return Err(CommandFailure::new(
            "STATIC_WEIGHTS_INVALID",
            "scoring.feature_weights must be finite non-negative numbers",
        ));
    }
    let mut matrix = Array2::<f32>::zeros((FEATURE_COUNT, FEATURE_COUNT));
    for (index, weight) in weights.iter().enumerate() {
        matrix[(index, index)] = weight * weight;
    }
    let canonical = serde_json::to_vec(&weights).map_err(|error| {
        CommandFailure::new(
            "STATIC_WEIGHTS_INVALID",
            format!("failed to canonicalize static weights: {error}"),
        )
    })?;
    let mut digest = Sha256::new();
    digest.update(b"static-feature-weights-v1\n");
    digest.update(&canonical);
    Ok((matrix, format!("{:x}", digest.finalize())))
}

fn contextual_matrix_sha256(matrix: &Array2<f32>) -> String {
    let mut digest = Sha256::new();
    digest.update(b"adaptive-context-matrix-v1\n");
    for value in matrix.iter() {
        digest.update(value.to_le_bytes());
    }
    format!("{:x}", digest.finalize())
}

fn effective_adaptive_matrix(
    request: &Request,
    learned_matrix: Option<&Array2<f32>>,
    learned_matrix_sha256: Option<&String>,
) -> Result<(Array2<f32>, String, u16), CommandFailure> {
    if request.scoring.algorithm == "static" {
        let (matrix, hash) = static_weight_matrix(request)?;
        return Ok((matrix, hash, 100));
    }
    if let Some(matrix) = learned_matrix {
        return Ok((
            matrix.clone(),
            learned_matrix_sha256
                .cloned()
                .expect("loaded learned matrix must have a hash"),
            request
                .scoring
                .adaptive
                .as_ref()
                .map(|settings| settings.learned_percent)
                .unwrap_or(0),
        ));
    }
    let (matrix, hash) = static_weight_matrix(request)?;
    Ok((matrix, hash, 0))
}
fn usage() -> &'static str {
    "Usage:\n  bliss-playlist-optimizer version [--json]\n  bliss-playlist-optimizer validate --request <request.json>\n  bliss-playlist-optimizer score --request <request.json>\n  bliss-playlist-optimizer route --request <request.json> [--timings] [--cache-dir <directory>] [--progress <progress.json>] [--trusted-request]\n  bliss-playlist-optimizer bridge --request <request.json> [--timings] [--cache-dir <directory>] [--progress <progress.json>] [--trusted-request]"
}

fn version_metadata_json() -> String {
    format!(
        "{{\"schema_version\":1,\"program\":\"{PROGRAM}\",\"version\":\"{VERSION}\",\"core_api\":\"0.1\",\"progress_sidecar\":true,\"trusted_request\":true,\"genre_policy\":true,\"candidate_library_scope\":true,\"destination_blocks\":true,\"guidance_spi_v2\":true,\"guidance_v3_reader_lifecycle_v1\":true,\"guidance_provider_env_v1\":true,\"fixed_gap_count_v1\":true,\"repeat_window_repair_v1\":true,\"duration_extension_v1\":true,\"automatic_improvement_v1\":true,\"bounded_signal_families_v1\":true}}"
    )
}

fn parse_request_command(args: &[String]) -> Option<(&str, &Path, RuntimeOptions)> {
    if args.len() < 3 || args[1] != "--request" {
        return None;
    }
    let command = args[0].as_str();
    if !matches!(command, "validate" | "score" | "route" | "bridge") {
        return None;
    }
    let mut options = RuntimeOptions::disabled();
    let mut index = 3;
    while index < args.len() {
        match args[index].as_str() {
            "--timings" if !options.timings => {
                options.timings = true;
                index += 1;
            }
            "--cache-dir" if options.cache_dir.is_none() && index + 1 < args.len() => {
                options.cache_dir = Some(PathBuf::from(&args[index + 1]));
                index += 2;
            }
            "--progress" if options.progress_path.is_none() && index + 1 < args.len() => {
                options.progress_path = Some(PathBuf::from(&args[index + 1]));
                index += 2;
            }
            "--trusted-request" if matches!(command, "route" | "bridge") => {
                options.validate_contracts = false;
                index += 1;
            }
            _ => return None,
        }
    }
    Some((command, Path::new(&args[2]), options))
}

fn default_parallel_workers(available: usize) -> usize {
    available.saturating_sub(1).max(1)
}

fn configure_parallelism() {
    if std::env::var_os("RAYON_NUM_THREADS").is_some() {
        return;
    }
    let available = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    rayon::ThreadPoolBuilder::new()
        .num_threads(default_parallel_workers(available))
        .build_global()
        .expect("Rayon pool must be configured before scoring starts");
}

fn hash_artifact(artifact: &Artifact, kind: &'static str) -> Result<String, CommandFailure> {
    let file = File::open(&artifact.path).map_err(|error| {
        CommandFailure::new(
            "ARTIFACT_UNREADABLE",
            format!("cannot read {kind} artifact '{}': {error}", artifact.path),
        )
    })?;
    let mut reader = BufReader::new(file);
    let mut digest = Sha256::new();
    let mut buffer = vec![0_u8; 1024 * 1024];
    loop {
        let count = reader.read(&mut buffer).map_err(|error| {
            CommandFailure::new(
                "ARTIFACT_UNREADABLE",
                format!("cannot read {kind} artifact '{}': {error}", artifact.path),
            )
        })?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    let actual = format!("{:x}", digest.finalize());
    verify_artifact_hash(artifact, kind, &actual)?;
    Ok(actual)
}

fn verify_artifact_hash(
    artifact: &Artifact,
    kind: &'static str,
    actual: &str,
) -> Result<(), CommandFailure> {
    if let Some(expected) = &artifact.sha256 {
        if !actual.eq_ignore_ascii_case(expected) {
            return Err(CommandFailure::new(
                "ARTIFACT_HASH_MISMATCH",
                format!(
                    "{kind} artifact '{}' does not match its declared SHA-256",
                    artifact.path
                ),
            ));
        }
    }
    Ok(())
}

fn library_cache_path(cache_dir: &Path, database_path: &str) -> PathBuf {
    let key = format!("{:x}", Sha256::digest(database_path.as_bytes()));
    cache_dir.join(format!("library-{key}.bin"))
}

fn load_library_cache(cache_dir: &Path, artifact: &Artifact) -> Option<LibraryCache> {
    let identity = artifact.cache_identity.as_deref()?;
    let path = library_cache_path(cache_dir, &artifact.path);
    let metadata = fs::metadata(&path).ok()?;
    if metadata.len() > MAX_LIBRARY_CACHE_BYTES {
        return None;
    }
    let bytes = fs::read(path).ok()?;
    let encoded = bytes.strip_prefix(LIBRARY_CACHE_MAGIC)?;
    if encoded.len() < 65 || encoded[64] != b'\n' {
        return None;
    }
    let declared_hash = std::str::from_utf8(&encoded[..64]).ok()?;
    let payload = &encoded[65..];
    let actual_hash = format!("{:x}", Sha256::digest(payload));
    if !actual_hash.eq_ignore_ascii_case(declared_hash) {
        return None;
    }
    let cache: LibraryCache = bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_limit(MAX_LIBRARY_CACHE_BYTES)
        .deserialize(payload)
        .ok()?;
    if cache.format_version != LIBRARY_CACHE_VERSION
        || cache.database_path != artifact.path
        || cache.database_identity != identity
        || !cache.library.is_consistent()
        || verify_artifact_hash(artifact, "database", &cache.database_sha256).is_err()
    {
        return None;
    }
    Some(cache)
}

fn store_library_cache(cache_dir: &Path, artifact: &Artifact, cache: &LibraryCache) {
    if artifact.cache_identity.is_none() || fs::create_dir_all(cache_dir).is_err() {
        return;
    }
    let Ok(payload) = bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .serialize(cache)
    else {
        return;
    };
    if payload.len() as u64 > MAX_LIBRARY_CACHE_BYTES {
        return;
    }
    let payload_hash = format!("{:x}", Sha256::digest(&payload));
    let mut bytes = Vec::with_capacity(LIBRARY_CACHE_MAGIC.len() + 65 + payload.len());
    bytes.extend_from_slice(LIBRARY_CACHE_MAGIC);
    bytes.extend_from_slice(payload_hash.as_bytes());
    bytes.push(b'\n');
    bytes.extend_from_slice(&payload);
    let destination = library_cache_path(cache_dir, &artifact.path);
    let temporary = destination.with_extension(format!("tmp-{}", std::process::id()));
    if fs::write(&temporary, bytes).is_err() {
        return;
    }
    if fs::rename(&temporary, &destination).is_err() {
        let _ = fs::remove_file(&destination);
        let _ = fs::rename(&temporary, &destination);
    }
}

fn read_artifact(
    artifact: &Artifact,
    kind: &'static str,
) -> Result<(Vec<u8>, String), CommandFailure> {
    let bytes = fs::read(&artifact.path).map_err(|error| {
        CommandFailure::new(
            "ARTIFACT_UNREADABLE",
            format!("cannot read {kind} artifact '{}': {error}", artifact.path),
        )
    })?;
    let actual = format!("{:x}", Sha256::digest(&bytes));
    if let Some(expected) = &artifact.sha256 {
        if !actual.eq_ignore_ascii_case(expected) {
            return Err(CommandFailure::new(
                "ARTIFACT_HASH_MISMATCH",
                format!(
                    "{kind} artifact '{}' does not match its declared SHA-256",
                    artifact.path
                ),
            ));
        }
    }
    Ok((bytes, actual))
}

fn load_local_candidate_inventory(
    artifact: &Artifact,
    database_artifact: &Artifact,
    library: &Library,
    validate_contracts: bool,
) -> Result<(HashSet<u64>, String), CommandFailure> {
    if artifact.schema_identity.as_deref() != Some("lms-local-candidate-inventory-v1") {
        return Err(CommandFailure::new(
            "CANDIDATE_INVENTORY_SCHEMA_MISMATCH",
            "artifacts.local_candidate_inventory must declare lms-local-candidate-inventory-v1",
        ));
    }
    let database_identity = database_artifact.cache_identity.as_deref().ok_or_else(|| {
        CommandFailure::new(
            "CANDIDATE_INVENTORY_DATABASE_IDENTITY_REQUIRED",
            "the database cache identity is required when a local candidate inventory is supplied",
        )
    })?;
    let (bytes, hash) = read_artifact(artifact, "local candidate inventory")?;
    let value = parse_json(&bytes, "local candidate inventory")?;
    if validate_contracts {
        validate_json(
            &value,
            LOCAL_CANDIDATE_INVENTORY_SCHEMA,
            "local candidate inventory",
        )?;
    }
    let inventory: LocalCandidateInventory = serde_json::from_value(value).map_err(|error| {
        CommandFailure::new(
            "CANDIDATE_INVENTORY_INVALID",
            format!("failed to decode local candidate inventory: {error}"),
        )
    })?;
    if inventory.schema_identity != "lms-local-candidate-inventory-v1" {
        return Err(CommandFailure::new(
            "CANDIDATE_INVENTORY_SCHEMA_MISMATCH",
            "the local candidate inventory payload has an unsupported schema identity",
        ));
    }
    if inventory.database_cache_identity != database_identity {
        return Err(CommandFailure::new(
            "CANDIDATE_INVENTORY_DATABASE_MISMATCH",
            "the local candidate inventory was generated for a different bliss.db identity",
        ));
    }
    let rows = inventory
        .allowed_row_ids
        .into_iter()
        .collect::<HashSet<_>>();
    if validate_contracts {
        let library_rows = library
            .metadata
            .iter()
            .map(|track| track.row_id)
            .collect::<HashSet<_>>();
        if let Some(unknown) = rows.iter().find(|row_id| !library_rows.contains(row_id)) {
            return Err(CommandFailure::new(
                "CANDIDATE_INVENTORY_UNKNOWN_ROW",
                format!(
                    "local candidate inventory contains unknown or unusable Bliss row {unknown}"
                ),
            ));
        }
    }
    Ok((rows, hash))
}

fn load_candidate_identities(
    artifact: &Artifact,
    database_artifact: &Artifact,
    library: &Library,
    allowed_rows: &HashSet<u64>,
) -> Result<(HashMap<usize, CandidateIdentity>, String), CommandFailure> {
    if artifact.schema_identity.as_deref() != Some("eligible-candidate-identities-v1") {
        return Err(CommandFailure::new(
            "CANDIDATE_IDENTITIES_SCHEMA_MISMATCH",
            "artifacts.candidate_identities must declare eligible-candidate-identities-v1",
        ));
    }
    let database_identity = database_artifact.cache_identity.as_deref().ok_or_else(|| {
        CommandFailure::new(
            "CANDIDATE_IDENTITIES_DATABASE_IDENTITY_REQUIRED",
            "the database cache identity is required when candidate identities are supplied",
        )
    })?;
    let (bytes, hash) = read_artifact(artifact, "candidate identities")?;
    let inventory: CandidateIdentityInventory =
        serde_json::from_slice(&bytes).map_err(|error| {
            CommandFailure::new(
                "CANDIDATE_IDENTITIES_INVALID",
                format!("failed to decode candidate identities: {error}"),
            )
        })?;
    if inventory.schema_identity != "eligible-candidate-identities-v1" {
        return Err(CommandFailure::new(
            "CANDIDATE_IDENTITIES_SCHEMA_MISMATCH",
            "the candidate-identity payload has an unsupported schema identity",
        ));
    }
    if inventory.database_cache_identity != database_identity {
        return Err(CommandFailure::new(
            "CANDIDATE_IDENTITIES_DATABASE_MISMATCH",
            "candidate identities were generated for a different bliss.db identity",
        ));
    }
    let row_to_index = library
        .metadata
        .iter()
        .enumerate()
        .map(|(index, metadata)| (metadata.row_id, index))
        .collect::<HashMap<_, _>>();
    let mut identities = HashMap::new();
    let mut candidate_ids = HashSet::new();
    let mut row_ids = HashSet::new();
    for identity in inventory.candidates {
        if !candidate_ids.insert(identity.candidate_id.clone()) || !row_ids.insert(identity.row_id)
        {
            return Err(CommandFailure::new(
                "CANDIDATE_IDENTITIES_DUPLICATE",
                "candidate identities contain a duplicate candidate or Bliss row ID",
            ));
        }
        if identity.candidate_id != bridge_candidate_id(identity.row_id) {
            return Err(CommandFailure::new(
                "CANDIDATE_IDENTITIES_ROW_MISMATCH",
                "candidate identity does not match its Bliss row ID",
            ));
        }
        if !allowed_rows.contains(&identity.row_id) {
            return Err(CommandFailure::new(
                "CANDIDATE_IDENTITIES_NONLOCAL_ROW",
                "candidate identities contain a row outside the selected local candidate library",
            ));
        }
        let index = row_to_index.get(&identity.row_id).copied().ok_or_else(|| {
            CommandFailure::new(
                "CANDIDATE_IDENTITIES_UNKNOWN_ROW",
                "candidate identities contain an unknown or unusable Bliss row",
            )
        })?;
        if identity
            .lms_urlmd5
            .as_deref()
            .is_none_or(|value| value.trim().is_empty())
        {
            return Err(CommandFailure::new(
                "CANDIDATE_IDENTITIES_URLMD5_REQUIRED",
                "candidate identities require an LMS URLMD5 for every eligible row",
            ));
        }
        identities.insert(index, identity);
    }
    if identities.len() != allowed_rows.len() {
        return Err(CommandFailure::new(
            "CANDIDATE_IDENTITIES_INCOMPLETE",
            "candidate identities do not cover every selected local candidate row",
        ));
    }
    Ok((identities, hash))
}

fn validate_json(
    value: &Value,
    schema_source: &str,
    kind: &'static str,
) -> Result<(), CommandFailure> {
    let schema: Value =
        serde_json::from_str(schema_source).expect("embedded schema must be valid JSON");
    let validator = jsonschema::validator_for(&schema).expect("embedded schema must compile");
    let errors: Vec<String> = validator
        .iter_errors(value)
        .map(|error| error.to_string())
        .collect();
    if errors.is_empty() {
        Ok(())
    } else {
        Err(CommandFailure::new(
            "INVALID_REQUEST",
            format!("{kind} schema validation failed: {}", errors.join("; ")),
        ))
    }
}

fn parse_json(bytes: &[u8], kind: &'static str) -> Result<Value, CommandFailure> {
    serde_json::from_slice(bytes).map_err(|error| {
        CommandFailure::new("INVALID_JSON", format!("invalid {kind} JSON: {error}"))
    })
}

fn decode_request(path: &Path) -> Result<Request, CommandFailure> {
    let request_bytes = fs::read(path).map_err(|error| {
        CommandFailure::new(
            "REQUEST_UNREADABLE",
            format!("cannot read request '{}': {error}", path.display()),
        )
    })?;
    let request_value = parse_json(&request_bytes, "request")?;
    validate_json(&request_value, REQUEST_SCHEMA, "request")?;
    serde_json::from_value(request_value).map_err(|error| {
        CommandFailure::new("INVALID_REQUEST", format!("cannot decode request: {error}"))
    })
}

fn decode_request_once(
    path: &Path,
    validate_contracts: bool,
) -> Result<(Request, String), CommandFailure> {
    let request_bytes = fs::read(path).map_err(|error| {
        CommandFailure::new(
            "REQUEST_UNREADABLE",
            format!("cannot read request '{}': {error}", path.display()),
        )
    })?;
    let request_sha256 = format!("{:x}", Sha256::digest(&request_bytes));
    let request_value = parse_json(&request_bytes, "request")?;
    if validate_contracts {
        validate_json(&request_value, REQUEST_SCHEMA, "request")?;
    }
    let request = serde_json::from_value(request_value).map_err(|error| {
        CommandFailure::new("INVALID_REQUEST", format!("cannot decode request: {error}"))
    })?;
    Ok((request, request_sha256))
}

fn validate_repeat_window_repair_fields(request: &Request) -> Result<(), CommandFailure> {
    if request.extension.mode != "repeat_window_repair" {
        return Ok(());
    }
    let extension = &request.extension;
    let incompatible = [
        (
            extension.additional_track_count.is_some(),
            "additional_track_count",
        ),
        (extension.target_track_count.is_some(), "target_track_count"),
        (extension.max_tracks_per_gap.is_some(), "max_tracks_per_gap"),
        (extension.tracks_per_gap.is_some(), "tracks_per_gap"),
        (extension.trigger_percentile.is_some(), "trigger_percentile"),
        (
            extension.allow_opening_track.is_some(),
            "allow_opening_track",
        ),
        (
            extension.allow_closing_track.is_some(),
            "allow_closing_track",
        ),
        (extension.destination_mode.is_some(), "destination_mode"),
        (extension.min_added_tracks.is_some(), "min_added_tracks"),
        (
            extension.direct_transition_caution.is_some(),
            "direct_transition_caution",
        ),
        (extension.search_effort.is_some(), "search_effort"),
    ]
    .into_iter()
    .filter_map(|(present, field)| present.then_some(field))
    .collect::<Vec<_>>();
    if !incompatible.is_empty() {
        return Err(CommandFailure::new(
            "REPEAT_WINDOW_REPAIR_FIELDS_INVALID",
            format!(
                "repeat_window_repair does not accept extension field(s): {}",
                incompatible.join(", ")
            ),
        ));
    }
    Ok(())
}

fn validate_automatic_improvement_fields(request: &Request) -> Result<(), CommandFailure> {
    let extension = &request.extension;
    let invalid = |message: &str| CommandFailure::new("AUTOMATIC_IMPROVEMENT_INVALID", message);
    if extension.mode != "automatic_improvement" {
        if extension.satisfy_repeat_windows.is_some() || extension.smooth_transitions.is_some() {
            return Err(invalid(
                "automatic improvement goals require automatic_improvement mode",
            ));
        }
        return Ok(());
    }
    let spacing = extension
        .satisfy_repeat_windows
        .ok_or_else(|| invalid("missing spacing goal"))?;
    let smoothing = extension
        .smooth_transitions
        .ok_or_else(|| invalid("missing smoothing goal"))?;
    if !spacing && !smoothing {
        return Err(invalid("at least one improvement goal must be enabled"));
    }
    if extension.max_added_tracks.is_none() {
        return Err(invalid("missing maximum additions budget"));
    }
    if smoothing && extension.trigger_percentile.is_none() {
        return Err(invalid("smoothing requires a trigger percentile"));
    }
    if extension
        .trigger_percentile
        .is_some_and(|value| !(0.0..=1.0).contains(&value))
    {
        return Err(invalid("trigger percentile must be between 0 and 1"));
    }
    if extension.additional_track_count.is_some()
        || extension.target_track_count.is_some()
        || extension.max_tracks_per_gap.is_some()
        || extension.tracks_per_gap.is_some()
        || extension.allow_opening_track.is_some()
        || extension.allow_closing_track.is_some()
        || extension.destination_mode.is_some()
        || extension.min_added_tracks.is_some()
        || extension.direct_transition_caution.is_some()
        || extension.search_effort.is_some()
    {
        return Err(invalid(
            "automatic improvement received incompatible extension fields",
        ));
    }
    Ok(())
}

fn prepare_runtime_request(
    path: &Path,
    options: &RuntimeOptions,
    timings: &mut StageTimings,
    progress: &mut ProgressReporter,
) -> Result<ValidatedRequest, CommandFailure> {
    progress.update(
        "request_decode",
        "Reading and validating optimizer request",
        None,
        None,
    );
    let started = Instant::now();
    let (request, request_sha256) = decode_request_once(path, options.validate_contracts)?;
    validate_repeat_window_repair_fields(&request)?;
    validate_automatic_improvement_fields(&request)?;
    timings.record("request_decode", started.elapsed());

    progress.update(
        "destination_repeat_preflight",
        "Checking destination repeat-window feasibility",
        None,
        None,
    );
    let started = Instant::now();
    preflight_destination_repeat_budget(&request)?;
    preflight_fixed_gap_repeat_budget(&request)?;
    timings.record("destination_repeat_preflight", started.elapsed());

    if let Some(identity) = &request.artifacts.database.schema_identity {
        if identity != "TracksV2" && identity != SUPPORTED_SCHEMA_IDENTITY {
            return Err(CommandFailure::new(
                "DATABASE_SCHEMA_MISMATCH",
                format!("unsupported database schema identity '{identity}'"),
            ));
        }
    }

    progress.update(
        "database_cache_read",
        "Checking optimizer library cache",
        None,
        None,
    );
    let started = Instant::now();
    let cached = options
        .cache_dir
        .as_deref()
        .and_then(|cache_dir| load_library_cache(cache_dir, &request.artifacts.database));
    timings.record("database_cache_read", started.elapsed());

    let (database_sha256, mut library, database_cache) = if let Some(cache) = cached {
        (cache.database_sha256, Some(cache.library), "hit")
    } else {
        progress.update("database_hash", "Hashing Bliss database", None, None);
        let started = Instant::now();
        let database_sha256 = hash_artifact(&request.artifacts.database, "database")?;
        timings.record("database_hash", started.elapsed());

        progress.update(
            "database_open",
            "Opening Bliss database and running integrity check",
            None,
            None,
        );
        let started = Instant::now();
        let database = BlissDatabase::open_read_only(&request.artifacts.database.path)
            .map_err(|error| CommandFailure::new("DATABASE_INVALID", error.to_string()))?;
        database
            .quick_check()
            .map_err(|error| CommandFailure::new("DATABASE_INTEGRITY_FAILED", error.to_string()))?;
        timings.record("database_open_and_integrity", started.elapsed());

        progress.update(
            "library_decode",
            "Loading usable Bliss rows from database",
            None,
            None,
        );
        let started = Instant::now();
        let library = load_usable_library(&database)?;
        timings.record("library_decode", started.elapsed());

        if let (Some(cache_dir), Some(identity)) = (
            options.cache_dir.as_deref(),
            request.artifacts.database.cache_identity.as_deref(),
        ) {
            let started = Instant::now();
            store_library_cache(
                cache_dir,
                &request.artifacts.database,
                &LibraryCache {
                    format_version: LIBRARY_CACHE_VERSION,
                    database_path: request.artifacts.database.path.clone(),
                    database_identity: identity.to_owned(),
                    database_sha256: database_sha256.clone(),
                    library: library.clone(),
                },
            );
            timings.record("database_cache_write", started.elapsed());
        }
        let cache_state =
            if options.cache_dir.is_some() && request.artifacts.database.cache_identity.is_some() {
                "miss"
            } else {
                "disabled"
            };
        (database_sha256, Some(library), cache_state)
    };

    progress.update(
        "track_identities_load",
        "Loading stable artist repeat identities",
        None,
        None,
    );
    let started = Instant::now();
    let track_identity_load =
        load_optional_track_identity_snapshot(request.artifacts.track_identities.as_ref());
    let track_identity_snapshot = track_identity_load.snapshot;
    let track_identities_sha256 = track_identity_load.sha256;
    let track_identities_state = track_identity_load.state;
    if let Some(library) = library.as_mut() {
        apply_track_identities(
            library,
            track_identity_snapshot.as_ref(),
            request.repeat_windows.artist_identity_mode,
        );
    }
    timings.record("track_identities_load", started.elapsed());

    progress.update(
        "local_candidate_inventory_load",
        "Loading LMS-local candidate inventory",
        None,
        None,
    );
    let started = Instant::now();
    let (local_candidate_rows, local_candidate_inventory_sha256) =
        if let Some(inventory) = &request.artifacts.local_candidate_inventory {
            let (rows, hash) = load_local_candidate_inventory(
                inventory,
                &request.artifacts.database,
                library
                    .as_ref()
                    .expect("runtime preparation always loads the library"),
                options.validate_contracts,
            )?;
            (Some(rows), Some(hash))
        } else {
            (None, None)
        };
    timings.record("local_candidate_inventory_load", started.elapsed());

    progress.update(
        "candidate_identities_load",
        "Loading provider candidate identities",
        None,
        None,
    );
    let started = Instant::now();
    let (candidate_identities, candidate_identities_sha256) =
        if let Some(identities) = &request.artifacts.candidate_identities {
            let allowed_rows = local_candidate_rows.as_ref().ok_or_else(|| {
                CommandFailure::new(
                    "CANDIDATE_IDENTITIES_LOCAL_INVENTORY_REQUIRED",
                    "candidate identities require artifacts.local_candidate_inventory",
                )
            })?;
            let (identities, hash) = load_candidate_identities(
                identities,
                &request.artifacts.database,
                library
                    .as_ref()
                    .expect("runtime preparation always loads the library"),
                allowed_rows,
            )?;
            (identities, Some(hash))
        } else {
            (HashMap::new(), None)
        };
    timings.record("candidate_identities_load", started.elapsed());

    progress.update("learned_matrix_load", "Loading scoring matrix", None, None);
    let started = Instant::now();
    let (learned_matrix, learned_matrix_sha256) =
        if let Some(matrix) = &request.artifacts.learned_matrix {
            let (bytes, hash) = read_artifact(matrix, "learned matrix")?;
            let text = std::str::from_utf8(&bytes).map_err(|error| {
                CommandFailure::new("MATRIX_INVALID", format!("matrix is not UTF-8: {error}"))
            })?;
            let parsed = bliss_mixer_core::matrix::parse_learned_matrix(text)
                .map_err(|error| CommandFailure::new("MATRIX_INVALID", error.to_string()))?;
            (Some(parsed), Some(hash))
        } else {
            if matches!(request.scoring.algorithm.as_str(), "learned_matrix") {
                return Err(CommandFailure::new(
                    "MATRIX_REQUIRED",
                    format!(
                        "{} scoring requires artifacts.learned_matrix",
                        request.scoring.algorithm
                    ),
                ));
            }
            (None, None)
        };
    timings.record("learned_matrix_load", started.elapsed());

    if let Some(identity) = &request.semantic_evidence.schema_identity {
        if identity != "semantic-evidence-v1" {
            return Err(CommandFailure::new(
                "SEMANTIC_SCHEMA_MISMATCH",
                format!("unsupported semantic evidence schema identity '{identity}'"),
            ));
        }
    }
    progress.update(
        "semantic_evidence_load",
        "Loading optional semantic evidence",
        None,
        None,
    );
    let started = Instant::now();
    let (semantic_bytes, semantic_evidence_sha256) =
        read_artifact(&request.semantic_evidence, "semantic evidence")?;
    let semantic_value = parse_json(&semantic_bytes, "semantic evidence")?;
    if options.validate_contracts {
        validate_json(&semantic_value, SEMANTIC_SCHEMA, "semantic evidence")?;
    }
    let semantic_bundle: semantic::EvidenceBundle = serde_json::from_value(semantic_value)
        .map_err(|error| {
            CommandFailure::new(
                "SEMANTIC_EVIDENCE_INVALID",
                format!("failed to decode semantic evidence: {error}"),
            )
        })?;
    semantic_bundle.validate().map_err(|error| {
        CommandFailure::new(
            "SEMANTIC_EVIDENCE_INVALID",
            format!("invalid semantic evidence: {error}"),
        )
    })?;
    timings.record("semantic_evidence_load", started.elapsed());

    progress.update(
        "source_resolution",
        "Resolving source tracks against Bliss rows",
        None,
        None,
    );
    let started = Instant::now();
    let library = library.expect("runtime preparation always loads the library");
    let file_to_index = library
        .metadata
        .iter()
        .enumerate()
        .map(|(index, track)| (track.file.as_str(), index))
        .collect::<HashMap<_, _>>();
    let mut source_ids = HashSet::new();
    let mut database_files = HashSet::new();
    for track in &request.source_tracks {
        if !source_ids.insert(track.id.as_str()) {
            return Err(CommandFailure::new(
                "DUPLICATE_SOURCE_TRACK",
                format!("duplicate source track id '{}'", track.id),
            ));
        }
        let database_file = track.database_file.as_deref().ok_or_else(|| {
            CommandFailure::new(
                "TRACK_IDENTITY_INCOMPLETE",
                format!("source track '{}' has no database_file identity", track.id),
            )
        })?;
        if !database_files.insert(database_file) {
            return Err(CommandFailure::new(
                "DUPLICATE_SOURCE_TRACK",
                format!("duplicate Bliss file identity '{database_file}'"),
            ));
        }
        let Some(_) = file_to_index.get(database_file).copied() else {
            return Err(CommandFailure::new(
                "TRACK_NOT_ANALYZED",
                format!(
                    "source track '{}' is absent or ignored in the Bliss database",
                    track.id
                ),
            ));
        };
    }
    for track in &request.history_tracks {
        let database_file = track.database_file.as_deref().ok_or_else(|| {
            CommandFailure::new(
                "TRACK_IDENTITY_INCOMPLETE",
                format!("history track '{}' has no database_file identity", track.id),
            )
        })?;
        let Some(_) = file_to_index.get(database_file).copied() else {
            return Err(CommandFailure::new(
                "TRACK_NOT_ANALYZED",
                format!(
                    "history track '{}' is absent or ignored in the Bliss database",
                    track.id
                ),
            ));
        };
    }
    timings.record("source_resolution", started.elapsed());

    // Start optional guidance providers only after the request, database, and
    // Source identities have passed validation. Providers receive only stable
    // route anchors at preparation time; the planners later send their bounded
    // acoustic shortlists at their shared ranking boundary.
    let guidance_anchors = request
        .source_tracks
        .iter()
        .chain(request.history_tracks.iter())
        .map(|track| bliss_playlist_guidance_spi::Anchor {
            anchor_id: track.id.clone(),
            track: bliss_playlist_guidance_spi::Candidate {
                candidate_id: track.id.clone(),
                lms_urlmd5: None,
                database_file: track.database_file.clone(),
                title: track.title.clone(),
                artist: track.artist.clone(),
                album: track.album.clone(),
                recording_mbid: track.recording_mbid.clone(),
                artist_mbids: track.artist_mbids.clone(),
            },
        })
        .collect::<Vec<_>>();
    let mut guidance_host = guidance::GuidanceHost::start(&request.guidance_addons);
    guidance_host.prepare(&request.job_id, guidance_anchors, &request.guidance_policy);
    let guidance_signal_count = 0;
    let guidance_addon_diagnostics = guidance_host.diagnostics.clone();

    let summary = ValidationSummary {
        schema_version: 1,
        program: PROGRAM,
        version: VERSION,
        job_id: request.job_id.clone(),
        valid: true,
        request_sha256,
        database_schema: SUPPORTED_SCHEMA_IDENTITY,
        database_sha256,
        learned_matrix_sha256,
        track_identities_sha256,
        track_identities_state,
        local_candidate_inventory_sha256,
        candidate_identities_sha256,
        local_candidate_track_count: local_candidate_rows.as_ref().map(HashSet::len),
        semantic_evidence_sha256,
        source_track_count: request.source_tracks.len(),
        guidance_addon_diagnostics: guidance_addon_diagnostics.clone(),
        guidance_signal_count,
    };
    Ok(ValidatedRequest {
        summary,
        request,
        learned_matrix,
        semantic_bundle,
        library: Some(library),
        local_candidate_rows,
        candidate_identities,
        database_cache,
        guidance_host,
    })
}

fn validate_request(path: &Path) -> Result<ValidationSummary, CommandFailure> {
    let request_bytes = fs::read(path).map_err(|error| {
        CommandFailure::new(
            "REQUEST_UNREADABLE",
            format!("cannot read request '{}': {error}", path.display()),
        )
    })?;
    let request_sha256 = format!("{:x}", Sha256::digest(&request_bytes));
    let request = decode_request(path)?;

    if let Some(identity) = &request.artifacts.database.schema_identity {
        if identity != "TracksV2" && identity != SUPPORTED_SCHEMA_IDENTITY {
            return Err(CommandFailure::new(
                "DATABASE_SCHEMA_MISMATCH",
                format!("unsupported database schema identity '{identity}'"),
            ));
        }
    }
    let (_, database_sha256) = read_artifact(&request.artifacts.database, "database")?;
    let database = BlissDatabase::open_read_only(&request.artifacts.database.path)
        .map_err(|error| CommandFailure::new("DATABASE_INVALID", error.to_string()))?;
    database
        .quick_check()
        .map_err(|error| CommandFailure::new("DATABASE_INTEGRITY_FAILED", error.to_string()))?;

    let track_identity_load =
        load_optional_track_identity_snapshot(request.artifacts.track_identities.as_ref());
    let track_identity_snapshot = track_identity_load.snapshot;
    let track_identities_sha256 = track_identity_load.sha256;
    let track_identities_state = track_identity_load.state;
    let mut validation_library = if request.artifacts.local_candidate_inventory.is_some() {
        Some(load_usable_library(&database)?)
    } else {
        None
    };
    if let Some(library) = validation_library.as_mut() {
        apply_track_identities(
            library,
            track_identity_snapshot.as_ref(),
            request.repeat_windows.artist_identity_mode,
        );
    }
    let (local_candidate_rows, local_candidate_inventory_sha256) =
        if let Some(inventory) = &request.artifacts.local_candidate_inventory {
            let (rows, hash) = load_local_candidate_inventory(
                inventory,
                &request.artifacts.database,
                validation_library
                    .as_ref()
                    .expect("validation library loaded"),
                true,
            )?;
            (Some(rows), Some(hash))
        } else {
            (None, None)
        };
    let learned_matrix_sha256 = if let Some(matrix) = &request.artifacts.learned_matrix {
        let (_, hash) = read_artifact(matrix, "learned matrix")?;
        bliss_mixer_core::matrix::load_learned_matrix(&matrix.path)
            .map_err(|error| CommandFailure::new("MATRIX_INVALID", error.to_string()))?;
        Some(hash)
    } else {
        if matches!(request.scoring.algorithm.as_str(), "learned_matrix") {
            return Err(CommandFailure::new(
                "MATRIX_REQUIRED",
                format!(
                    "{} scoring requires artifacts.learned_matrix",
                    request.scoring.algorithm
                ),
            ));
        }
        None
    };

    if let Some(identity) = &request.semantic_evidence.schema_identity {
        if identity != "semantic-evidence-v1" {
            return Err(CommandFailure::new(
                "SEMANTIC_SCHEMA_MISMATCH",
                format!("unsupported semantic evidence schema identity '{identity}'"),
            ));
        }
    }
    let (semantic_bytes, semantic_evidence_sha256) =
        read_artifact(&request.semantic_evidence, "semantic evidence")?;
    let semantic_value = parse_json(&semantic_bytes, "semantic evidence")?;
    validate_json(&semantic_value, SEMANTIC_SCHEMA, "semantic evidence")?;

    let mut source_ids = HashSet::new();
    let mut database_files = HashSet::new();
    for track in &request.source_tracks {
        if !source_ids.insert(track.id.as_str()) {
            return Err(CommandFailure::new(
                "DUPLICATE_SOURCE_TRACK",
                format!("duplicate source track id '{}'", track.id),
            ));
        }
        let database_file = track.database_file.as_deref().ok_or_else(|| {
            CommandFailure::new(
                "TRACK_IDENTITY_INCOMPLETE",
                format!("source track '{}' has no database_file identity", track.id),
            )
        })?;
        if !database_files.insert(database_file) {
            return Err(CommandFailure::new(
                "DUPLICATE_SOURCE_TRACK",
                format!("duplicate Bliss file identity '{database_file}'"),
            ));
        }
        let row_id = database
            .usable_row_id_for_file(database_file)
            .map_err(|error| CommandFailure::new("DATABASE_QUERY_FAILED", error.to_string()))?;
        let Some(_) = row_id else {
            return Err(CommandFailure::new(
                "TRACK_NOT_ANALYZED",
                format!(
                    "source track '{}' is absent or ignored in the Bliss database",
                    track.id
                ),
            ));
        };
    }
    for track in &request.history_tracks {
        let database_file = track.database_file.as_deref().ok_or_else(|| {
            CommandFailure::new(
                "TRACK_IDENTITY_INCOMPLETE",
                format!("history track '{}' has no database_file identity", track.id),
            )
        })?;
        let row_id = database
            .usable_row_id_for_file(database_file)
            .map_err(|error| CommandFailure::new("DATABASE_QUERY_FAILED", error.to_string()))?;
        let Some(_) = row_id else {
            return Err(CommandFailure::new(
                "TRACK_NOT_ANALYZED",
                format!(
                    "history track '{}' is absent or ignored in the Bliss database",
                    track.id
                ),
            ));
        };
    }

    Ok(ValidationSummary {
        schema_version: 1,
        program: PROGRAM,
        version: VERSION,
        job_id: request.job_id,
        valid: true,
        request_sha256,
        database_schema: SUPPORTED_SCHEMA_IDENTITY,
        database_sha256,
        learned_matrix_sha256,
        track_identities_sha256,
        track_identities_state,
        local_candidate_inventory_sha256,
        candidate_identities_sha256: None,
        local_candidate_track_count: local_candidate_rows.as_ref().map(HashSet::len),
        semantic_evidence_sha256,
        source_track_count: request.source_tracks.len(),
        guidance_addon_diagnostics: Vec::new(),
        guidance_signal_count: 0,
    })
}

fn score_request(path: &Path) -> Result<ScoringArtifact, CommandFailure> {
    let validation = validate_request(path)?;
    let request = decode_request(path)?;
    if !matches!(request.scoring.algorithm.as_str(), "adaptive" | "static") {
        return Err(CommandFailure::new(
            "SCORING_ALGORITHM_UNSUPPORTED",
            format!(
                "the score command currently supports adaptive/static scoring, not '{}'",
                request.scoring.algorithm
            ),
        ));
    }
    let settings = request.scoring.adaptive.as_ref().ok_or_else(|| {
        CommandFailure::new(
            "ADAPTIVE_SETTINGS_REQUIRED",
            "adaptive scoring requires scoring.adaptive settings",
        )
    })?;
    let learned_matrix = if let Some(matrix_artifact) = request.artifacts.learned_matrix.as_ref() {
        Some(
            bliss_mixer_core::matrix::load_learned_matrix(&matrix_artifact.path)
                .map_err(|error| CommandFailure::new("MATRIX_INVALID", error.to_string()))?,
        )
    } else {
        None
    };
    let (scoring_matrix, scoring_matrix_sha256, effective_learned_percent) =
        effective_adaptive_matrix(
            &request,
            learned_matrix.as_ref(),
            validation.learned_matrix_sha256.as_ref(),
        )?;
    let database = BlissDatabase::open_read_only(&request.artifacts.database.path)
        .map_err(|error| CommandFailure::new("DATABASE_INVALID", error.to_string()))?;

    let mut features = Vec::with_capacity(request.source_tracks.len());
    for track in &request.source_tracks {
        let database_file = track.database_file.as_deref().ok_or_else(|| {
            CommandFailure::new(
                "TRACK_IDENTITY_INCOMPLETE",
                format!("source track '{}' has no database_file identity", track.id),
            )
        })?;
        let row_id = database
            .usable_row_id_for_file(database_file)
            .map_err(|error| CommandFailure::new("DATABASE_QUERY_FAILED", error.to_string()))?
            .ok_or_else(|| {
                CommandFailure::new(
                    "TRACK_NOT_ANALYZED",
                    format!(
                        "source track '{}' is absent or ignored in the Bliss database",
                        track.id
                    ),
                )
            })?;
        let metrics = database
            .raw_metrics(row_id)
            .map_err(|error| CommandFailure::new("DATABASE_QUERY_FAILED", error.to_string()))?
            .ok_or_else(|| {
                CommandFailure::new(
                    "TRACK_METRICS_MISSING",
                    format!("source track '{}' has no Bliss feature vector", track.id),
                )
            })?;
        features.push(metrics);
    }

    let static_scoring = request.scoring.algorithm == "static";
    let scored = score_adaptive_sequence(
        &features,
        Some(&scoring_matrix),
        effective_learned_percent,
        settings.seed_limit,
    )
    .map_err(|error| CommandFailure::new("ADAPTIVE_SCORING_FAILED", error.to_string()))?;

    let legs: Vec<_> = scored
        .into_iter()
        .map(|leg| ContextualLeg {
            position: leg.position,
            seed_start: leg.seed_start,
            seed_track_ids: request.source_tracks[leg.seed_start..leg.position]
                .iter()
                .map(|track| track.id.clone())
                .collect(),
            candidate_track_id: request.source_tracks[leg.position].id.clone(),
            algorithm: if static_scoring {
                "static-weights".to_owned()
            } else {
                leg.algorithm.to_string()
            },
            distance: f64::from(leg.distance),
        })
        .collect();
    if legs.iter().any(|leg| !leg.distance.is_finite()) {
        return Err(CommandFailure::new(
            "NON_FINITE_SCORE",
            "adaptive scoring produced a non-finite transition",
        ));
    }
    let transition_sum: f64 = legs.iter().map(|leg| leg.distance).sum();
    let worst_transition = legs.iter().map(|leg| leg.distance).fold(0.0_f64, f64::max);

    Ok(ScoringArtifact {
        schema_version: 1,
        artifact_kind: "contextual-adaptive-scoring-v1",
        program: PROGRAM,
        version: VERSION,
        core_api: "0.1",
        job_id: request.job_id,
        request_sha256: validation.request_sha256,
        database_sha256: validation.database_sha256,
        learned_matrix_sha256: scoring_matrix_sha256,
        semantic_evidence_sha256: validation.semantic_evidence_sha256,
        algorithm_requested: request.scoring.algorithm,
        learned_percent: effective_learned_percent,
        seed_limit: settings.seed_limit,
        parallel_execution: "rayon-indexed",
        source_track_ids: request
            .source_tracks
            .iter()
            .map(|track| track.id.clone())
            .collect(),
        legs,
        transition_sum,
        worst_transition,
        objective: transition_sum + 2.0 * worst_transition,
    })
}

fn load_usable_library(database: &BlissDatabase) -> Result<Library, CommandFailure> {
    let tracks = database
        .all_usable_tracks()
        .map_err(|error| CommandFailure::new("DATABASE_QUERY_FAILED", error.to_string()))?;
    let mut metadata_rows = Vec::with_capacity(tracks.len());
    let mut route_tracks = Vec::with_capacity(tracks.len());
    for track in tracks {
        let row_id = track.row_id;
        let features = track.features;
        let metadata = track.metadata;
        let artist_key = repeat_key(&metadata.artist.unwrap_or_default());
        let album_key = repeat_key(&metadata.album.unwrap_or_default());
        let title_key = repeat_key(&metadata.title.unwrap_or_default());
        metadata_rows.push(LibraryMetadata {
            row_id,
            file: metadata.file,
            title_key,
            genres: bliss_mixer_core::genre::genres_from_field(metadata.genre.as_deref()),
        });
        route_tracks.push(route::RouteTrack {
            features,
            artist_repeat_keys: artist_repeat_keys(
                &ArtistIdentitySet::legacy(&artist_key),
                ArtistRepeatMode::ExactBlissCredit,
            ),
            artist_key,
            album_key,
        });
    }
    Ok(Library {
        metadata: metadata_rows,
        tracks: route_tracks,
    })
}

fn load_optional_track_identity_snapshot(artifact: Option<&Artifact>) -> TrackIdentityLoad {
    let Some(artifact) = artifact else {
        return TrackIdentityLoad {
            snapshot: None,
            sha256: None,
            state: "not_supplied",
        };
    };
    if artifact.schema_identity.as_deref() != Some("lyrion-track-identities-v1") {
        eprintln!(
            "{PROGRAM}: artist repeat identity snapshot declares an unsupported schema; using exact Bliss artist credits"
        );
        return TrackIdentityLoad {
            snapshot: None,
            sha256: None,
            state: "fallback_schema_mismatch",
        };
    }
    let hash = match hash_artifact(artifact, "track identities") {
        Ok(hash) => hash,
        Err(error) => {
            eprintln!(
                "{PROGRAM}: artist repeat identity snapshot is unavailable or does not match its declaration ({}); using exact Bliss artist credits",
                error.message
            );
            return TrackIdentityLoad {
                snapshot: None,
                sha256: None,
                state: "fallback_artifact_invalid",
            };
        }
    };
    match TrackIdentitySnapshot::open_read_only(&artifact.path) {
        Ok(snapshot) => TrackIdentityLoad {
            snapshot: Some(snapshot),
            sha256: Some(hash),
            state: "loaded",
        },
        Err(error) => {
            eprintln!(
                "{PROGRAM}: artist repeat identity snapshot is invalid ({error}); using exact Bliss artist credits"
            );
            TrackIdentityLoad {
                snapshot: None,
                sha256: Some(hash),
                state: "fallback_snapshot_invalid",
            }
        }
    }
}

fn apply_track_identities(
    library: &mut Library,
    snapshot: Option<&TrackIdentitySnapshot>,
    mode: ArtistRepeatMode,
) {
    for (metadata, track) in library.metadata.iter().zip(library.tracks.iter_mut()) {
        let identity = snapshot
            .and_then(|snapshot| snapshot.get(&metadata.file))
            .cloned()
            .unwrap_or_else(|| ArtistIdentitySet::legacy(&track.artist_key))
            .with_legacy_credit(&track.artist_key);
        track.artist_repeat_keys = artist_repeat_keys(&identity, mode);
    }
}

fn bridge_candidate_id(row_id: u64) -> String {
    format!("bliss-row-{row_id}")
}

/// Requests optional provider guidance for one already membership-checked,
/// acoustically short-listed source gap.  The provider receives no candidate
/// outside that shortlist; an unavailable identity simply leaves the
/// candidate without provider-specific metadata.
struct GuidanceRuntime<'a> {
    host: &'a mut guidance::GuidanceHost,
    library: &'a Library,
    candidate_identities: &'a HashMap<usize, CandidateIdentity>,
    weights: &'a guidance::GuidanceWeights,
}

fn score_guidance_for_gap(
    runtime: &mut GuidanceRuntime<'_>,
    job_id: &str,
    left_anchor_id: &str,
    right_anchor_id: &str,
    candidates: &[usize],
) -> guidance::GuidanceBatch {
    score_guidance(
        runtime.host,
        &format!("{job_id}:gap:{left_anchor_id}:{right_anchor_id}"),
        bliss_playlist_guidance_spi::ScoreContext {
            scope: bliss_playlist_guidance_spi::GuidanceScope::Edge,
            left_anchor_id: Some(left_anchor_id.to_owned()),
            right_anchor_id: Some(right_anchor_id.to_owned()),
            context_track_ids: vec![left_anchor_id.to_owned(), right_anchor_id.to_owned()],
        },
        candidates,
        runtime.library,
        runtime.candidate_identities,
        runtime.weights,
    )
}

fn score_guidance(
    host: &mut guidance::GuidanceHost,
    request_id: &str,
    context: bliss_playlist_guidance_spi::ScoreContext,
    candidates: &[usize],
    library: &Library,
    candidate_identities: &HashMap<usize, CandidateIdentity>,
    weights: &guidance::GuidanceWeights,
) -> guidance::GuidanceBatch {
    let mut ordered = candidates.to_vec();
    ordered.sort_by_key(|candidate| library.metadata(*candidate).row_id);
    ordered.dedup();
    let candidate_index = ordered
        .iter()
        .map(|candidate| {
            (
                bridge_candidate_id(library.metadata(*candidate).row_id),
                *candidate,
            )
        })
        .collect::<BTreeMap<_, _>>();
    let provider_candidates = ordered
        .iter()
        .map(|candidate| provider_candidate(*candidate, library, candidate_identities))
        .collect::<Vec<_>>();
    host.score(
        request_id,
        context,
        provider_candidates,
        weights,
        &candidate_index,
    )
}

fn provider_candidate(
    library_index: usize,
    library: &Library,
    identities: &HashMap<usize, CandidateIdentity>,
) -> bliss_playlist_guidance_spi::Candidate {
    fn present(value: Option<&String>) -> Option<String> {
        value.filter(|value| !value.trim().is_empty()).cloned()
    }

    let metadata = library.metadata(library_index);
    let identity = identities.get(&library_index);
    let mut artist_mbids = identity
        .map(|identity| identity.artist_mbids.clone())
        .unwrap_or_default();
    if let Some(artist_mbid) = identity.and_then(|identity| present(identity.artist_mbid.as_ref()))
    {
        artist_mbids.push(artist_mbid);
    }
    artist_mbids.retain(|value| !value.trim().is_empty());
    artist_mbids.sort();
    artist_mbids.dedup();

    bliss_playlist_guidance_spi::Candidate {
        candidate_id: identity
            .map(|identity| identity.candidate_id.clone())
            .unwrap_or_else(|| bridge_candidate_id(metadata.row_id)),
        lms_urlmd5: identity.and_then(|identity| present(identity.lms_urlmd5.as_ref())),
        database_file: Some(metadata.file.clone()),
        title: identity.and_then(|identity| present(identity.title.as_ref())),
        artist: identity.and_then(|identity| present(identity.artist.as_ref())),
        album: identity.and_then(|identity| present(identity.album.as_ref())),
        recording_mbid: identity.and_then(|identity| present(identity.recording_mbid.as_ref())),
        artist_mbids,
    }
}

fn source_semantic_identity(
    source: &SourceTrack,
    metadata: &LibraryMetadata,
    route_track: &route::RouteTrack,
) -> semantic::TrackIdentity {
    let artist_name = source
        .artist
        .as_deref()
        .map(semantic::normalize_identity)
        .unwrap_or_else(|| route_track.artist_key.clone());
    let mut artist_ids = source.artist_mbids.clone();
    artist_ids.push(semantic::canonical_artist_id(&artist_name));
    artist_ids.sort();
    artist_ids.dedup();
    semantic::TrackIdentity {
        recording_id: source.id.clone(),
        recording_mbid: source.recording_mbid.clone(),
        title_name: source
            .title
            .as_deref()
            .map(semantic::normalize_identity)
            .unwrap_or_else(|| metadata.title_key.clone()),
        artist_ids,
        artist_name,
    }
}

fn source_artist_repeat_keys(
    source: &SourceTrack,
    library_track: &route::RouteTrack,
    mode: ArtistRepeatMode,
) -> Vec<String> {
    if source.artist_identity_keys.is_empty() && source.primary_artist_identity_key.is_none() {
        return library_track.artist_repeat_keys.clone();
    }
    let identity = ArtistIdentitySet {
        shared_keys: source.artist_identity_keys.clone(),
        primary_key: source.primary_artist_identity_key.clone(),
        legacy_credit: source.artist.clone().unwrap_or_default(),
    };
    artist_repeat_keys(&identity, mode)
}

fn candidate_semantic_identity(
    library_index: usize,
    library: &Library,
) -> semantic::CandidateIdentity {
    let metadata = library.metadata(library_index);
    let route_track = library.track(library_index);
    semantic::CandidateIdentity {
        candidate: library_index,
        track: semantic::TrackIdentity {
            recording_id: bridge_candidate_id(metadata.row_id),
            recording_mbid: None,
            title_name: metadata.title_key.clone(),
            artist_ids: vec![semantic::canonical_artist_id(&route_track.artist_key)],
            artist_name: route_track.artist_key.clone(),
        },
    }
}

fn inserted_anchor_semantic_identity(
    library_index: usize,
    library: &Library,
    identities: &HashMap<usize, CandidateIdentity>,
) -> semantic::TrackIdentity {
    let mut track = candidate_semantic_identity(library_index, library).track;
    if let Some(identity) = identities.get(&library_index) {
        track.recording_mbid = identity.recording_mbid.clone();
        if let Some(title) = identity.title.as_deref().filter(|value| !value.is_empty()) {
            track.title_name = semantic::normalize_identity(title);
        }
        if let Some(artist) = identity.artist.as_deref().filter(|value| !value.is_empty()) {
            track.artist_name = semantic::normalize_identity(artist);
        }
        track
            .artist_ids
            .extend(identity.artist_mbids.iter().cloned());
        track
            .artist_ids
            .extend(identity.artist_mbid.iter().cloned());
        track
            .artist_ids
            .push(semantic::canonical_artist_id(&track.artist_name));
        track.artist_ids.sort();
        track.artist_ids.dedup();
    }
    track
}

fn bridge_candidate_artifact(
    evaluation: &bridge::BridgeCandidateEvaluation,
    semantics: &semantic::CandidateSemantics,
    guidance_contributions: Vec<guidance::AppliedGuidanceContribution>,
    library: &Library,
) -> BridgeCandidateArtifact {
    BridgeCandidateArtifact {
        candidate_id: bridge_candidate_id(library.metadata(evaluation.candidate).row_id),
        semantic_tier: semantics.tier,
        semantic_evidence: semantics.evidence.clone(),
        guidance_contributions,
        left_distance: evaluation.left_distance,
        right_distance: evaluation.right_distance,
        left_percentile: evaluation.left_percentile,
        right_percentile: evaluation.right_percentile,
        max_percentile: evaluation.max_percentile,
        detour_percentile: evaluation.detour_percentile,
    }
}

fn endpoint_candidate_artifact(
    selected: &preview::SelectedEndpoint,
    library: &Library,
) -> EndpointCandidateArtifact {
    EndpointCandidateArtifact {
        candidate_id: bridge_candidate_id(library.metadata(selected.evaluation.candidate).row_id),
        semantic_tier: selected.semantics.tier,
        semantic_evidence: selected.semantics.evidence.clone(),
        distance: selected.evaluation.distance,
        percentile: selected.evaluation.percentile,
    }
}

fn select_fixed_source_extension(
    target_track_count: usize,
    max_target_track_count: Option<usize>,
    source_library_indices: &[usize],
    selected_library_route: &[usize],
    eligible_candidates: &[usize],
    preserve_source_order: bool,
    context: FixedSourceExtensionContext<'_>,
) -> Result<FixedSourceExtensionResult, CommandFailure> {
    let FixedSourceExtensionContext {
        tracks,
        learned_matrix,
        route_config,
        selection,
        shortlist_limit,
        mut guidance,
        duration_goal,
        progress,
    } = context;
    if target_track_count < source_library_indices.len()
        || (target_track_count == source_library_indices.len() && duration_goal.is_none())
    {
        return Err(CommandFailure::new(
            "FIXED_SOURCE_EXTENSION_TARGET_INVALID",
            format!(
                "fixed-source extension target {target_track_count} must exceed the {} source tracks",
                source_library_indices.len()
            ),
        ));
    }
    let maximum_target_track_count = max_target_track_count
        .unwrap_or(target_track_count)
        .min(source_library_indices.len() + eligible_candidates.len());
    if maximum_target_track_count < target_track_count {
        return Err(CommandFailure::new(
            "FIXED_SOURCE_EXTENSION_TARGET_INVALID",
            format!(
                "fixed-source extension maximum target {maximum_target_track_count} is below the minimum target {target_track_count}"
            ),
        ));
    }
    let minimum_requested = target_track_count - source_library_indices.len();
    let maximum_requested = maximum_target_track_count - source_library_indices.len();
    if minimum_requested > eligible_candidates.len() {
        return Err(CommandFailure::new(
            "FIXED_SOURCE_EXTENSION_INFEASIBLE",
            format!(
                "fixed-source extension needs at least {minimum_requested} additions but only {} local analyzed candidates are eligible",
                eligible_candidates.len()
            ),
        ));
    }
    let dynamic_target = maximum_target_track_count > target_track_count;

    // The complete, immutable source set defines relevance. Newly selected
    // tracks never enter this context, which prevents iterative taste drift.
    progress.update(
        "extension_relevance_model",
        format!(
            "Building fixed-source relevance model from {} source tracks",
            source_library_indices.len()
        ),
        Some(0),
        Some(source_library_indices.len()),
    );
    let seed_features = source_library_indices
        .iter()
        .map(|index| tracks[*index].features)
        .collect::<Vec<_>>();
    let relevance = bliss_playlist_optimizer::contextual::prepare_adaptive_context(
        &seed_features,
        learned_matrix,
        route_config.learned_percent,
    )
    .map_err(|error| {
        CommandFailure::new("FIXED_SOURCE_EXTENSION_SCORING_FAILED", error.to_string())
    })?;
    progress.update(
        "extension_candidate_scoring",
        format!(
            "Scoring {} local candidates against the fixed source set",
            eligible_candidates.len()
        ),
        Some(0),
        Some(eligible_candidates.len()),
    );
    const EXTENSION_PROGRESS_CHUNK: usize = 4096;
    let mut ranked = Vec::with_capacity(eligible_candidates.len());
    let mut scored = 0usize;
    for chunk in eligible_candidates.chunks(EXTENSION_PROGRESS_CHUNK) {
        let mut chunk_ranked = chunk
            .par_iter()
            .map(|candidate| {
                (
                    *candidate,
                    relevance.distance_to(&tracks[*candidate].features),
                )
            })
            .collect::<Vec<_>>();
        scored += chunk_ranked.len();
        ranked.append(&mut chunk_ranked);
        progress.update(
            "extension_candidate_scoring",
            format!(
                "Scored {scored}/{} local candidates against the fixed source set",
                eligible_candidates.len()
            ),
            Some(scored),
            Some(eligible_candidates.len()),
        );
    }
    progress.update(
        "extension_candidate_sorting",
        format!("Sorting {} scored addition candidates", ranked.len()),
        None,
        None,
    );
    ranked.par_sort_unstable_by(|left, right| {
        left.1
            .total_cmp(&right.1)
            .then_with(|| left.0.cmp(&right.0))
    });

    // Variation is deliberately downstream of Bliss relevance. Optional
    // providers only reorder a bounded, quality-controlled pool. A target
    // share receives a wider Bliss-ranked discovery batch first, then narrows
    // back to the smallest prefix that contains enough supported candidates.
    let guidance_weights = guidance
        .as_ref()
        .map(|guidance| guidance.weights.clone())
        .unwrap_or_default();
    let guidance_enabled = guidance_weights.is_enabled();
    let ranked_candidate_ids = ranked.iter().map(|entry| entry.0).collect::<Vec<_>>();
    let no_contributions = BTreeMap::new();
    let discovery_plan = fixed_source_guidance_pool_plan(
        maximum_requested,
        shortlist_limit,
        selection.variation_percent,
        &guidance_weights,
        &ranked_candidate_ids,
        &no_contributions,
    );
    progress.update(
        "extension_selection_pool",
        format!(
            "Preparing Bliss-ranked guidance discovery pool: {}/{} candidates",
            discovery_plan.provider_scored_limit,
            ranked.len(),
        ),
        Some(discovery_plan.provider_scored_limit),
        Some(ranked.len()),
    );
    let provider_guidance = guidance
        .as_mut()
        .map(|guidance| {
            score_guidance(
                guidance.host,
                &format!("{}:fixed-source", guidance.job_id),
                bliss_playlist_guidance_spi::ScoreContext {
                    scope: bliss_playlist_guidance_spi::GuidanceScope::Global,
                    left_anchor_id: None,
                    right_anchor_id: None,
                    context_track_ids: guidance.source_anchor_ids.clone(),
                },
                &ranked[..discovery_plan.provider_scored_limit]
                    .iter()
                    .map(|entry| entry.0)
                    .collect::<Vec<_>>(),
                guidance.library,
                guidance.candidate_identities,
                guidance.weights,
            )
        })
        .unwrap_or_default();
    let provider_adjustments = provider_guidance.adjustment_by_candidate;
    let provider_contributions = provider_guidance.contributions_by_candidate;
    let selection_plan = fixed_source_guidance_pool_plan(
        maximum_requested,
        shortlist_limit,
        selection.variation_percent,
        &guidance_weights,
        &ranked_candidate_ids,
        &provider_contributions,
    );
    let pool_limit = selection_plan.selection_limit;
    if selection_plan.expanded_for_target_support {
        progress.update(
            "extension_selection_pool",
            format!(
                "Expanded Bliss-qualified addition pool to {pool_limit} candidates so configured guidance targets have supported alternatives"
            ),
            Some(pool_limit),
            Some(discovery_plan.provider_scored_limit),
        );
    }
    let guidance_candidate_pool =
        guidance_enabled.then(|| FixedSourceGuidanceCandidatePoolArtifact {
            bliss_ranked_candidate_count: ranked.len(),
            baseline_candidate_pool_count: selection_plan.baseline_limit,
            provider_scored_candidate_count: discovery_plan.provider_scored_limit,
            selected_candidate_pool_count: pool_limit,
            expanded_for_target_support: selection_plan.expanded_for_target_support,
            target_channels: guidance_weights.target_share_diagnostics(
                &ranked_candidate_ids[..pool_limit],
                &provider_contributions,
            ),
        });
    let mut selection_order = ranked[..pool_limit].to_vec();
    let target_share_weights = guidance_weights.target_share_weights(
        &selection_order
            .iter()
            .map(|entry| entry.0)
            .collect::<Vec<_>>(),
        &provider_contributions,
    );
    let has_target_shares = guidance_weights.has_target_shares();
    if selection.variation_percent > 0 {
        progress.update(
            "extension_selection_pool",
            format!(
                "Applying variation and optional guidance within {pool_limit} Bliss-qualified candidates"
            ),
            Some(0),
            Some(pool_limit),
        );
        let variation = f64::from(selection.variation_percent) / 100.0;
        let mut rng = StdRng::seed_from_u64(selection.generation_seed);
        let pool_size = selection_order.len();
        let mut sampled = selection_order
            .into_iter()
            .enumerate()
            .map(|(rank, entry)| {
                let target_share_weight =
                    target_share_weights.get(&entry.0).copied().unwrap_or(1.0);
                let guidance_weight = fixed_source_variation_candidate_weight(
                    rank,
                    pool_size,
                    target_share_weight,
                    provider_adjustments.get(&entry.0).copied().unwrap_or(0.0),
                );
                let uniform = rng.gen::<f64>().max(f64::MIN_POSITIVE);
                // Variation changes the random draw, not the target-share
                // calculation. Its small temperature exponent keeps greater
                // variation from collapsing the candidate choice back to the
                // very top of the Bliss-ranked pool.
                let key = -uniform.ln() / guidance_weight.powf(1.0 - variation * 0.5);
                (key, rank, entry)
            })
            .collect::<Vec<_>>();
        sampled.sort_by(|left, right| {
            left.0
                .total_cmp(&right.0)
                .then_with(|| left.1.cmp(&right.1))
        });
        selection_order = sampled.into_iter().map(|(_, _, entry)| entry).collect();
    } else if guidance_enabled {
        progress.update(
            "extension_selection_pool",
            format!(
                "Applying deterministic optional guidance within {pool_limit} Bliss-qualified candidates"
            ),
            Some(0),
            Some(pool_limit),
        );
        // With zero Variation the result remains deterministic. Target-share
        // multipliers mirror DSTM's acoustic base curve inside the same
        // Bliss-qualified pool; unconfigured channels retain the historical
        // bounded provider adjustment.
        let pool_size = selection_order.len();
        let maximum_shift = pool_size as f64 * 0.20;
        let mut guided = selection_order
            .into_iter()
            .enumerate()
            .map(|(rank, entry)| {
                let provider_guidance = provider_adjustments.get(&entry.0).copied().unwrap_or(0.0);
                let historical_rank = rank as f64 - maximum_shift * provider_guidance;
                let rank_fraction = if pool_size > 1 {
                    rank as f64 / (pool_size - 1) as f64
                } else {
                    0.0
                };
                let acoustic_weight = (-std::f64::consts::LN_10 * rank_fraction).exp();
                let target_share_weight =
                    target_share_weights.get(&entry.0).copied().unwrap_or(1.0);
                let target_rank =
                    -(acoustic_weight * target_share_weight).ln() - 2.0 * provider_guidance;
                (
                    if has_target_shares {
                        target_rank
                    } else {
                        historical_rank
                    },
                    rank,
                    entry,
                )
            })
            .collect::<Vec<_>>();
        guided.sort_by(|left, right| {
            left.0
                .total_cmp(&right.0)
                .then_with(|| left.1.cmp(&right.1))
        });
        selection_order = guided.into_iter().map(|(_, _, entry)| entry).collect();
    }
    // Candidates outside the quality-controlled pool remain a deterministic
    // feasibility fallback. They can satisfy repeat capacity but never replace
    // an available selection from the varied acoustic pool.
    let in_pool = selection_order
        .iter()
        .map(|entry| entry.0)
        .collect::<HashSet<_>>();
    selection_order.extend(
        ranked
            .iter()
            .copied()
            .filter(|entry| !in_pool.contains(&entry.0)),
    );

    let mut last_failure = CommandFailure::new(
        "FIXED_SOURCE_EXTENSION_INFEASIBLE",
        "no fixed-source extension target was evaluated",
    );
    let plans = if let Some(goal) = &duration_goal {
        let candidates = selection_order
            .iter()
            .filter_map(|(index, _)| {
                goal.candidate_durations
                    .get(index)
                    .copied()
                    .map(
                        |duration_ms| bliss_playlist_optimizer::duration_membership::Candidate {
                            id: *index,
                            duration_ms,
                        },
                    )
            })
            .collect::<Vec<_>>();
        progress.update(
            "extension_membership_selection",
            format!(
                "Searching duration-compatible combinations among {} candidates",
                candidates.len()
            ),
            None,
            None,
        );
        let search = bliss_playlist_optimizer::duration_membership::find_memberships_with_filter(
            &candidates,
            goal.minimum_added_ms,
            goal.maximum_added_ms,
            maximum_requested,
            100_000,
            128,
            |additions| {
                let total = source_library_indices.len() + additions.len();
                let artist_capacity = if route_config.artist_window == 0 {
                    usize::MAX
                } else {
                    total.div_ceil(route_config.artist_window + 1)
                };
                let album_capacity = if route_config.album_window == 0 {
                    usize::MAX
                } else {
                    total.div_ceil(route_config.album_window + 1)
                };
                let mut artists = HashMap::<&str, usize>::new();
                let mut albums = HashMap::<&str, usize>::new();
                for index in source_library_indices.iter().chain(additions.iter()) {
                    for artist in route::artist_repeat_capacity_keys(&tracks[*index]) {
                        *artists.entry(artist).or_default() += 1;
                    }
                    *albums.entry(&tracks[*index].album_key).or_default() += 1;
                }
                artists.values().all(|count| *count <= artist_capacity)
                    && albums.values().all(|count| *count <= album_capacity)
            },
        );
        if search.memberships.is_empty() {
            return Err(CommandFailure::new(
                "DURATION_TARGET_NOT_FOUND",
                if search.search_limited {
                    "the bounded search did not find an eligible combination within the duration range"
                } else {
                    "no eligible combination was found within the duration range"
                },
            ));
        }
        search
            .memberships
            .into_iter()
            .map(|members| (source_library_indices.len() + members.len(), Some(members)))
            .collect::<Vec<_>>()
    } else {
        (target_track_count..=maximum_target_track_count)
            .map(|count| (count, None))
            .collect::<Vec<_>>()
    };
    for (candidate_target_track_count, duration_members) in plans {
        let requested = candidate_target_track_count - source_library_indices.len();
        // Membership selection follows relevance order while applying the
        // necessary per-key capacity implied by each repeat window. Routing then
        // optimizes the complete fixed membership, allowing added tracks to make a
        // repeated-artist or repeated-album seed set feasible.
        progress.update(
            "extension_membership_selection",
            if dynamic_target && duration_goal.is_none() {
                format!(
                    "Trying repeat-safe target {candidate_target_track_count}/{maximum_target_track_count}: selecting {requested} additions from {} ordered candidates",
                    selection_order.len()
                )
            } else {
                format!(
                    "Selecting {requested} repeat-safe additions from {} ordered candidates",
                    selection_order.len()
                )
            },
            Some(source_library_indices.len()),
            Some(candidate_target_track_count),
        );
        let artist_capacity = if route_config.artist_window == 0 {
            usize::MAX
        } else {
            candidate_target_track_count.div_ceil(route_config.artist_window + 1)
        };
        let album_capacity = if route_config.album_window == 0 {
            usize::MAX
        } else {
            candidate_target_track_count.div_ceil(route_config.album_window + 1)
        };
        let mut artist_counts = HashMap::<&str, usize>::new();
        let mut album_counts = HashMap::<&str, usize>::new();
        for index in source_library_indices {
            for artist in route::artist_repeat_capacity_keys(&tracks[*index]) {
                *artist_counts.entry(artist).or_default() += 1;
            }
            *album_counts.entry(&tracks[*index].album_key).or_default() += 1;
        }
        if artist_counts.values().any(|count| *count > artist_capacity)
            || album_counts.values().any(|count| *count > album_capacity)
        {
            last_failure = CommandFailure::new(
                "FIXED_SOURCE_EXTENSION_INFEASIBLE",
                format!(
                    "the source membership exceeds the repeat-window capacity at target {candidate_target_track_count}"
                ),
            );
            continue;
        }

        let mut membership = selected_library_route.to_vec();
        let mut additions = Vec::with_capacity(requested);
        let mut considered = 0usize;
        let duration_members =
            duration_members.map(|members| members.into_iter().collect::<HashSet<_>>());
        for (candidate, distance) in selection_order.iter().copied() {
            if requested == 0 {
                break;
            }
            if duration_members
                .as_ref()
                .is_some_and(|members| !members.contains(&candidate))
            {
                continue;
            }
            considered += 1;
            let artists = route::artist_repeat_capacity_keys(&tracks[candidate]);
            let album = tracks[candidate].album_key.as_str();
            if artists
                .iter()
                .any(|artist| artist_counts.get(artist).copied().unwrap_or(0) >= artist_capacity)
                || album_counts.get(album).copied().unwrap_or(0) >= album_capacity
            {
                if considered.is_multiple_of(EXTENSION_PROGRESS_CHUNK) {
                    progress.update(
                        "extension_membership_selection",
                        format!(
                            "Selected {}/{} additions after checking {considered} candidates for target {candidate_target_track_count}",
                            additions.len(),
                            requested
                        ),
                        Some(source_library_indices.len() + additions.len()),
                        Some(candidate_target_track_count),
                    );
                }
                continue;
            }
            membership.push(candidate);
            additions.push(FixedSourceExtensionAddition {
                candidate,
                relevance_distance: distance,
                semantics: semantic::CandidateSemantics {
                    candidate,
                    tier: semantic::SemanticTier::BlissOnly,
                    evidence: Vec::new(),
                },
                guidance_contributions: provider_contributions
                    .get(&candidate)
                    .cloned()
                    .unwrap_or_default(),
            });
            for artist in artists {
                *artist_counts.entry(artist).or_default() += 1;
            }
            *album_counts.entry(album).or_default() += 1;
            progress.update(
                "extension_membership_selection",
                format!(
                    "Selected {}/{} additions after checking {considered} candidates for target {candidate_target_track_count}",
                    additions.len(),
                    requested
                ),
                Some(source_library_indices.len() + additions.len()),
                Some(candidate_target_track_count),
            );
            if additions.len() == requested {
                break;
            }
        }
        if additions.len() != requested {
            last_failure = CommandFailure::new(
                "FIXED_SOURCE_EXTENSION_INFEASIBLE",
                format!(
                    "repeat-safe membership selection found {} of {requested} required additions for target {candidate_target_track_count}",
                    additions.len()
                ),
            );
            continue;
        }
        let route_attempt = if preserve_source_order {
            progress.update(
                "extension_route_placement",
                format!(
                    "Placing {} additions around {} preserved source anchors for target {candidate_target_track_count}",
                    additions.len(),
                    source_library_indices.len()
                ),
                Some(source_library_indices.len()),
                Some(candidate_target_track_count),
            );
            place_fixed_source_extension_additions_preserving_source_order(
                selected_library_route,
                &additions,
                tracks,
                learned_matrix,
                route_config,
            )
            .map(|(route, metrics)| (route, "fixed-source-extension-preserve-order", metrics))
        } else {
            let route_message = format!(
                "Routing {} selected tracks after choosing {} additions for target {candidate_target_track_count}: fixed starts, {} restarts, reversal and relocation local search",
                membership.len(),
                additions.len(),
                route_config.restart_count
            );
            progress.update("extension_route_search", &route_message, None, None);
            let route_progress = Arc::new(Mutex::new(RouteProgressSnapshot {
                total_tasks: route_config.restart_count * 2 + 5,
                ..RouteProgressSnapshot::default()
            }));
            let heartbeat_progress = Arc::clone(&route_progress);
            let track_count = membership.len();
            let _heartbeat = progress.dynamic_heartbeat(
                "extension_route_search",
                Duration::from_secs(2),
                move || {
                    let snapshot = heartbeat_progress
                        .lock()
                        .map(|guard| *guard)
                        .unwrap_or_default();
                    let phase = match snapshot.phase {
                        "adaptive" => "primary route",
                        "adaptive-arc" => "energy-arc route",
                        other => other,
                    };
                    format!(
                        "Routing {track_count} selected tracks: {phase}, completed {}/{} route tasks, {} local-search passes",
                        snapshot.completed_tasks,
                        snapshot.total_tasks,
                        snapshot.local_search_passes
                    )
                },
            );
            let route_tracks = membership
                .iter()
                .map(|index| tracks[*index].clone())
                .collect::<Vec<_>>();
            let route_progress_writer = Arc::clone(&route_progress);
            route::optimize_adaptive_route_with_progress(
                &route_tracks,
                learned_matrix,
                route_config,
                move |event| {
                    if let Ok(mut snapshot) = route_progress_writer.lock() {
                        *snapshot = RouteProgressSnapshot {
                            phase: event.phase,
                            completed_tasks: event.completed_tasks,
                            total_tasks: event.total_tasks,
                            local_search_passes: event.local_search_passes,
                        };
                    }
                },
            )
            .map(|result| {
                let final_route = result
                    .selected
                    .route
                    .iter()
                    .map(|index| membership[*index])
                    .collect::<Vec<_>>();
                (
                    final_route,
                    result.selected.strategy,
                    result.selected.metrics,
                )
            })
            .map_err(|error| {
                CommandFailure::new("FIXED_SOURCE_EXTENSION_ROUTE_FAILED", error.to_string())
            })
        };
        let (final_route, selected_strategy, route_metrics) = match route_attempt {
            Ok(result) => result,
            Err(error) => {
                last_failure = error;
                continue;
            }
        };
        let repeat_violations = route::repeat_violations(&final_route, tracks, route_config);
        if !repeat_violations.is_empty() {
            last_failure = CommandFailure::new(
                "FIXED_SOURCE_EXTENSION_ROUTE_FAILED",
                format!("target {candidate_target_track_count} still violates repeat windows"),
            );
            continue;
        }
        if dynamic_target
            && duration_goal.is_none()
            && candidate_target_track_count > target_track_count
        {
            progress.update(
                "extension_route_search",
                format!(
                    "Accepted dynamic repeat-safe target {candidate_target_track_count} after the minimum target {target_track_count} was not routeable"
                ),
                Some(candidate_target_track_count),
                Some(maximum_target_track_count),
            );
        }
        return Ok(FixedSourceExtensionResult {
            final_route,
            additions,
            selected_strategy,
            route_metrics,
            guidance_candidate_pool,
        });
    }
    Err(last_failure)
}

#[cfg(test)]
fn optimize_route_request(path: &Path) -> Result<RouteArtifact, CommandFailure> {
    optimize_route_request_with_options(path, &RuntimeOptions::disabled())
}

fn optimize_route_request_with_options(
    path: &Path,
    options: &RuntimeOptions,
) -> Result<RouteArtifact, CommandFailure> {
    let overall_started = Instant::now();
    let mut progress = ProgressReporter::new(options.progress_path.clone());
    progress.update("starting", "Starting route optimization", None, None);
    let mut timings = StageTimings::default();
    let validated = prepare_runtime_request(path, options, &mut timings, &mut progress)?;
    let ValidatedRequest {
        summary: validation,
        request,
        learned_matrix,
        semantic_bundle: _,
        library,
        local_candidate_rows: _,
        candidate_identities: _,
        database_cache,
        mut guidance_host,
    } = validated;
    let guidance_reader_lifecycle = guidance_host.finish_readers();
    drop(guidance_host);
    if !matches!(request.scoring.algorithm.as_str(), "adaptive" | "static") {
        return Err(CommandFailure::new(
            "SCORING_ALGORITHM_UNSUPPORTED",
            format!(
                "the route command currently supports adaptive/static scoring, not '{}'",
                request.scoring.algorithm
            ),
        ));
    }
    if request.route.ordering_policy != "optimize_order" {
        return Err(CommandFailure::new(
            "ROUTE_POLICY_UNSUPPORTED",
            format!(
                "the route command currently supports optimize_order, not '{}'",
                request.route.ordering_policy
            ),
        ));
    }
    if request.route.objective != "bottleneck_then_sum" {
        return Err(CommandFailure::new(
            "ROUTE_OBJECTIVE_UNSUPPORTED",
            format!(
                "the route command currently supports bottleneck_then_sum, not '{}'",
                request.route.objective
            ),
        ));
    }
    if request.route.start_track_id.is_some() || request.route.destination_track_id.is_some() {
        return Err(CommandFailure::new(
            "ROUTE_LOCK_UNSUPPORTED",
            "start and destination locks are not implemented in this route-search slice",
        ));
    }
    if request.route.search.time_budget_ms.is_some() {
        return Err(CommandFailure::new(
            "TIME_BUDGET_UNSUPPORTED",
            "time-budget termination is not deterministic and is not implemented yet",
        ));
    }
    if request.extension.mode != "none" {
        return Err(CommandFailure::new(
            "EXTENSION_MODE_UNSUPPORTED",
            "route search must complete before bridge extension is enabled",
        ));
    }

    let adaptive = request.scoring.adaptive.as_ref().ok_or_else(|| {
        CommandFailure::new(
            "ADAPTIVE_SETTINGS_REQUIRED",
            "adaptive scoring requires scoring.adaptive settings",
        )
    })?;
    let seed_limit = adaptive.seed_limit;
    let deterministic_seed = request.route.search.deterministic_seed;
    let restart_count = request.route.search.restart_count;
    let (learned_matrix, scoring_matrix_sha256, learned_percent) = effective_adaptive_matrix(
        &request,
        learned_matrix.as_ref(),
        validation.learned_matrix_sha256.as_ref(),
    )?;
    let library = library.expect("runtime validation always provides a decoded library");
    let file_to_index = library
        .metadata
        .iter()
        .enumerate()
        .map(|(index, track)| (track.file.as_str(), index))
        .collect::<HashMap<_, _>>();
    progress.update(
        "source_track_materialization",
        "Preparing route feature vectors",
        None,
        None,
    );
    let started = Instant::now();
    let mut tracks = Vec::with_capacity(request.source_tracks.len());
    for source in &request.source_tracks {
        let database_file = source.database_file.as_deref().ok_or_else(|| {
            CommandFailure::new(
                "TRACK_IDENTITY_INCOMPLETE",
                format!("source track '{}' has no database_file identity", source.id),
            )
        })?;
        let library_index = file_to_index.get(database_file).copied().ok_or_else(|| {
            CommandFailure::new(
                "TRACK_NOT_ANALYZED",
                format!(
                    "source track '{}' is absent or ignored in the Bliss database",
                    source.id
                ),
            )
        })?;
        let route_track = library.track(library_index);
        let artist = source
            .artist
            .clone()
            .unwrap_or_else(|| route_track.artist_key.clone());
        let album = source
            .album
            .clone()
            .unwrap_or_else(|| route_track.album_key.clone());
        tracks.push(route::RouteTrack {
            features: route_track.features,
            artist_key: repeat_key(&artist),
            artist_repeat_keys: source_artist_repeat_keys(
                source,
                route_track,
                request.repeat_windows.artist_identity_mode,
            ),
            album_key: repeat_key(&album),
        });
    }
    timings.record("source_track_materialization", started.elapsed());

    let config = route::SearchConfig {
        seed_limit,
        learned_percent,
        deterministic_seed,
        restart_count,
        artist_window: request.repeat_windows.artist,
        album_window: request.repeat_windows.album,
    };
    let route_total_tasks = restart_count * 2 + 5;
    progress.update(
        "route_search",
        format!(
            "Searching route through {} tracks with {} restarts",
            tracks.len(),
            restart_count
        ),
        None,
        None,
    );
    let route_progress = Arc::new(Mutex::new(RouteProgressSnapshot {
        total_tasks: route_total_tasks,
        ..RouteProgressSnapshot::default()
    }));
    let heartbeat_progress = Arc::clone(&route_progress);
    let route_track_count = tracks.len();
    let _heartbeat = progress.dynamic_heartbeat("route_search", Duration::from_secs(2), move || {
        let snapshot = heartbeat_progress
            .lock()
            .map(|guard| *guard)
            .unwrap_or_default();
        let phase = match snapshot.phase {
            "adaptive" => "primary route",
            "adaptive-arc" => "energy-arc route",
            other => other,
        };
        format!(
            "Searching route through {route_track_count} tracks: {phase}, completed {}/{} route tasks, {} local-search passes",
            snapshot.completed_tasks,
            snapshot.total_tasks,
            snapshot.local_search_passes
        )
    });
    let route_progress_writer = Arc::clone(&route_progress);
    let started = Instant::now();
    let result = route::optimize_adaptive_route_with_progress(
        &tracks,
        &learned_matrix,
        &config,
        move |event| {
            if let Ok(mut snapshot) = route_progress_writer.lock() {
                *snapshot = RouteProgressSnapshot {
                    phase: event.phase,
                    completed_tasks: event.completed_tasks,
                    total_tasks: event.total_tasks,
                    local_search_passes: event.local_search_passes,
                };
            }
        },
    )
    .map_err(|error| CommandFailure::new("ROUTE_SEARCH_FAILED", error.to_string()))?;
    timings.record("route_search", started.elapsed());
    progress.update(
        "route_search",
        "Route search completed",
        Some(route_total_tasks),
        Some(route_total_tasks),
    );
    let selected_track_ids = route_track_ids(&result.selected.route, &request.source_tracks);
    let track_window_satisfied_by_unique_membership = request.repeat_windows.track == 0
        || selected_track_ids.iter().collect::<HashSet<_>>().len() == selected_track_ids.len();
    let primary = route_candidate_artifact(&result.primary, &request.source_tracks);
    let arc = route_candidate_artifact(&result.arc, &request.source_tracks);
    let violations: Vec<_> = result
        .violations
        .into_iter()
        .map(|violation| RepeatViolationArtifact {
            kind: violation.kind,
            positions: violation.positions,
        })
        .collect();

    let scoring_provenance = build_scoring_provenance(
        &request,
        &validation,
        ScoringProvenanceInput {
            context_policy: "rolling-recent-track-context",
            seed_policy: "up-to-seed-limit preceding selected route tracks",
            effective_base_learned_percent: learned_percent,
            base_matrix_sha256: &scoring_matrix_sha256,
            gap_context_mode: None,
        },
    );

    let mut artifact = RouteArtifact {
        schema_version: 1,
        artifact_kind: "adaptive-route-v1",
        program: PROGRAM,
        version: VERSION,
        core_api: "0.1",
        job_id: request.job_id,
        request_sha256: validation.request_sha256,
        database_sha256: validation.database_sha256,
        learned_matrix_sha256: scoring_matrix_sha256,
        semantic_evidence_sha256: validation.semantic_evidence_sha256,
        guidance_addon_diagnostics: validation.guidance_addon_diagnostics.clone(),
        guidance_reader_lifecycle,
        guidance_signal_count: validation.guidance_signal_count,
        algorithm_requested: request.scoring.algorithm,
        learned_percent,
        seed_limit,
        deterministic_seed,
        restart_count,
        parallel_execution: "rayon-restarts-indexed",
        search_tasks: result.search_tasks,
        selected_strategy: result.selected.strategy,
        selected_track_ids,
        primary,
        arc,
        repeat_validation: RepeatValidationArtifact {
            valid: violations.is_empty(),
            track_window_satisfied_by_unique_membership,
            violations,
        },
        scoring_provenance,
        performance: None,
    };
    artifact.performance = timings.finish(options.timings, overall_started, database_cache);
    progress.update("completed", "Optimization finished", None, None);
    Ok(artifact)
}

#[allow(clippy::too_many_arguments)]
fn analyze_bridge_validated(
    validation: ValidationSummary,
    request: Request,
    semantic_bundle: semantic::EvidenceBundle,
    learned_matrix: Array2<f32>,
    scoring_matrix_sha256: String,
    learned_percent: u16,
    library: Library,
    local_candidate_rows: Option<HashSet<u64>>,
    candidate_identities: HashMap<usize, CandidateIdentity>,
    guidance_host: &mut guidance::GuidanceHost,
    timings: &mut StageTimings,
    progress: &mut ProgressReporter,
) -> Result<BridgeAnalysisArtifact, CommandFailure> {
    let guidance_weights = guidance::GuidanceWeights::from_policy(&request.guidance_policy);
    let adaptive = request.scoring.adaptive.as_ref().ok_or_else(|| {
        CommandFailure::new(
            "ADAPTIVE_SETTINGS_REQUIRED",
            "adaptive scoring requires scoring.adaptive settings",
        )
    })?;
    let seed_limit = adaptive.seed_limit;
    let deterministic_seed = request.route.search.deterministic_seed;
    let restart_count = request.route.search.restart_count;
    let destination_effort = (request.extension.mode == "destination_route")
        .then(|| destination_search_effort(request.extension.search_effort.as_deref()));
    let retained_candidate_limit = destination_effort.map_or_else(
        || {
            request
                .extension
                .candidate_limit
                .unwrap_or(DEFAULT_RETAINED_CANDIDATES)
        },
        |effort| effort.candidate_limit,
    );
    let shortlist_limit = destination_effort.map_or_else(
        || request.extension.shortlist_limit.unwrap_or(usize::MAX),
        |effort| effort.shortlist_limit,
    );
    let destination_beam_width = destination_effort
        .map(|effort| effort.beam_width)
        .unwrap_or(EXACT_COUNT_BEAM_WIDTH);
    let (max_added_tracks, trigger_percentile, requested_exact_count) =
        match request.extension.mode.as_str() {
            "automatic" | "automatic_improvement" => (
                Some(request.extension.max_added_tracks.ok_or_else(|| {
                    CommandFailure::new(
                        "AUTOMATIC_BRIDGE_BUDGET_REQUIRED",
                        "automatic extension requires extension.max_added_tracks",
                    )
                })?),
                if request.extension.mode == "automatic_improvement"
                    && request.extension.smooth_transitions == Some(false)
                {
                    None
                } else {
                    Some(request.extension.trigger_percentile.ok_or_else(|| {
                        CommandFailure::new(
                            "AUTOMATIC_TRIGGER_REQUIRED",
                            "automatic extension requires extension.trigger_percentile",
                        )
                    })?)
                },
                None,
            ),
            "exact_count" => (
                None,
                None,
                Some(request.extension.additional_track_count.ok_or_else(|| {
                    CommandFailure::new(
                        "EXACT_COUNT_REQUIRED",
                        "exact_count extension requires extension.additional_track_count",
                    )
                })?),
            ),
            "fixed_gap_count" => (None, None, None),
            "repeat_window_repair" => (None, None, None),
            "fixed_source_extension" => (None, None, None),
            "destination_route" => (
                Some(request.extension.max_added_tracks.ok_or_else(|| {
                    CommandFailure::new(
                        "DESTINATION_ROUTE_MAX_REQUIRED",
                        "destination_route requires extension.max_added_tracks",
                    )
                })?),
                Some(request.extension.trigger_percentile.ok_or_else(|| {
                    CommandFailure::new(
                        "DESTINATION_ROUTE_TRIGGER_REQUIRED",
                        "destination_route requires extension.trigger_percentile",
                    )
                })?),
                if request.extension.destination_mode.as_deref() == Some("exact") {
                    Some(request.extension.additional_track_count.ok_or_else(|| {
                        CommandFailure::new(
                            "DESTINATION_ROUTE_COUNT_REQUIRED",
                            "exact destination_route requires extension.additional_track_count",
                        )
                    })?)
                } else {
                    None
                },
            ),
            _ => unreachable!("bridge mode is checked before analysis"),
        };
    progress.update(
        "source_track_materialization",
        format!(
            "Preparing {} source tracks against {} usable Bliss rows",
            request.source_tracks.len(),
            library.len()
        ),
        None,
        None,
    );
    let started = Instant::now();
    let mut file_to_index = HashMap::with_capacity(library.len());
    for (index, track) in library.metadata.iter().enumerate() {
        if file_to_index.insert(track.file.clone(), index).is_some() {
            return Err(CommandFailure::new(
                "DATABASE_INVALID",
                format!("duplicate usable Bliss file identity '{}'", track.file),
            ));
        }
    }

    let mut source_files = HashSet::new();
    let mut source_identities = HashMap::<String, HashSet<String>>::new();
    let mut source_library_indices = Vec::with_capacity(request.source_tracks.len());
    let mut source_route_tracks = Vec::with_capacity(request.source_tracks.len());
    let mut source_semantic_identities = Vec::with_capacity(request.source_tracks.len());
    for source in &request.source_tracks {
        let database_file = source.database_file.as_deref().ok_or_else(|| {
            CommandFailure::new(
                "TRACK_IDENTITY_INCOMPLETE",
                format!("source track '{}' has no database_file identity", source.id),
            )
        })?;
        let library_index = file_to_index.get(database_file).copied().ok_or_else(|| {
            CommandFailure::new(
                "TRACK_NOT_ANALYZED",
                format!(
                    "source track '{}' is absent or ignored in the Bliss database",
                    source.id
                ),
            )
        })?;
        let metadata = library.metadata(library_index);
        let route_track = library.track(library_index);
        let artist_key = source
            .artist
            .as_deref()
            .map(repeat_key)
            .unwrap_or_else(|| route_track.artist_key.clone());
        let album_key = source
            .album
            .as_deref()
            .map(repeat_key)
            .unwrap_or_else(|| route_track.album_key.clone());
        let title_key = source
            .title
            .as_deref()
            .map(repeat_key)
            .unwrap_or_else(|| metadata.title_key.clone());
        source_files.insert(metadata.file.clone());
        source_identities
            .entry(artist_key.clone())
            .or_default()
            .insert(title_key);
        source_library_indices.push(library_index);
        source_semantic_identities.push(source_semantic_identity(source, metadata, route_track));
        source_route_tracks.push(route::RouteTrack {
            features: route_track.features,
            artist_key,
            artist_repeat_keys: source_artist_repeat_keys(
                source,
                route_track,
                request.repeat_windows.artist_identity_mode,
            ),
            album_key,
        });
    }
    let mut history_library_indices = Vec::with_capacity(request.history_tracks.len());
    let mut history_semantic_identities = Vec::with_capacity(request.history_tracks.len());
    for history in &request.history_tracks {
        let database_file = history.database_file.as_deref().ok_or_else(|| {
            CommandFailure::new(
                "TRACK_IDENTITY_INCOMPLETE",
                format!(
                    "history track '{}' has no database_file identity",
                    history.id
                ),
            )
        })?;
        let library_index = file_to_index.get(database_file).copied().ok_or_else(|| {
            CommandFailure::new(
                "TRACK_NOT_ANALYZED",
                format!(
                    "history track '{}' is absent from the Bliss database",
                    history.id
                ),
            )
        })?;
        history_library_indices.push(library_index);
        history_semantic_identities.push(source_semantic_identity(
            history,
            library.metadata(library_index),
            library.track(library_index),
        ));
    }
    let all_semantic_identities = history_semantic_identities
        .iter()
        .chain(source_semantic_identities.iter())
        .cloned()
        .collect::<Vec<_>>();
    timings.record("source_track_materialization", started.elapsed());

    let route_config = route::SearchConfig {
        seed_limit,
        learned_percent,
        deterministic_seed,
        restart_count,
        artist_window: request.repeat_windows.artist,
        album_window: request.repeat_windows.album,
    };
    let base_route_config = if request.extension.mode == "fixed_gap_count" {
        // Each source-to-source step will contain this many bridge tracks.
        // Compare anchors at their projected final positions, not at their
        // positions in the source-only route.
        let projected_step = request
            .extension
            .tracks_per_gap
            .unwrap_or(0)
            .saturating_add(1);
        route::SearchConfig {
            artist_window: route_config.artist_window / projected_step,
            album_window: route_config.album_window / projected_step,
            ..route_config.clone()
        }
    } else if matches!(
        request.extension.mode.as_str(),
        "fixed_source_extension" | "repeat_window_repair"
    ) || (request.extension.mode == "automatic_improvement"
        && request.extension.satisfy_repeat_windows == Some(true))
    {
        route::SearchConfig {
            artist_window: 0,
            album_window: 0,
            ..route_config.clone()
        }
    } else {
        route_config.clone()
    };
    let base_route_total_tasks = restart_count * 2 + 5;
    progress.update(
        "route_search",
        format!(
            "Preparing base route for {} source tracks with {} restarts",
            source_route_tracks.len(),
            restart_count
        ),
        None,
        None,
    );
    let started = Instant::now();
    let (
        selected_local_route,
        mut selected_strategy,
        mut selected_route_objective,
        parallel_execution,
    ) = match request.route.ordering_policy.as_str() {
        "optimize_order" => {
            let route_progress = Arc::new(Mutex::new(RouteProgressSnapshot {
                total_tasks: base_route_total_tasks,
                ..RouteProgressSnapshot::default()
            }));
            let heartbeat_progress = Arc::clone(&route_progress);
            let route_track_count = source_route_tracks.len();
            let _heartbeat = progress.dynamic_heartbeat("route_search", Duration::from_secs(2), move || {
                let snapshot = heartbeat_progress
                    .lock()
                    .map(|guard| *guard)
                    .unwrap_or_default();
                let phase = match snapshot.phase {
                    "adaptive" => "primary route",
                    "adaptive-arc" => "energy-arc route",
                    other => other,
                };
                format!(
                    "Preparing base route for {route_track_count} source tracks: {phase}, completed {}/{} route tasks, {} local-search passes",
                    snapshot.completed_tasks,
                    snapshot.total_tasks,
                    snapshot.local_search_passes
                )
            });
            let route_progress_writer = Arc::clone(&route_progress);
            let result = route::optimize_adaptive_route_with_progress(
                &source_route_tracks,
                &learned_matrix,
                &base_route_config,
                move |event| {
                    if let Ok(mut snapshot) = route_progress_writer.lock() {
                        *snapshot = RouteProgressSnapshot {
                            phase: event.phase,
                            completed_tasks: event.completed_tasks,
                            total_tasks: event.total_tasks,
                            local_search_passes: event.local_search_passes,
                        };
                    }
                },
            )
            .map_err(|error| CommandFailure::new("ROUTE_SEARCH_FAILED", error.to_string()))?;
            (
                result.selected.route,
                result.selected.strategy,
                result.selected.metrics.objective,
                "rayon-route-restarts-and-candidates-indexed",
            )
        }
        "preserve_order" | "queue_destination" => {
            let preserved = (0..source_route_tracks.len()).collect::<Vec<_>>();
            let violations = if request.route.ordering_policy == "queue_destination" {
                Vec::new()
            } else {
                route::repeat_violations(&preserved, &source_route_tracks, &base_route_config)
            };
            if !violations.is_empty()
                && !matches!(
                    request.extension.mode.as_str(),
                    "fixed_gap_count" | "repeat_window_repair"
                )
                && !(request.extension.mode == "automatic_improvement"
                    && request.extension.satisfy_repeat_windows == Some(true))
            {
                return Err(CommandFailure::new(
                    "PRESERVED_ANCHOR_REPEAT_CONFLICT",
                    format!(
                        "the immutable source order has {} repeat-window violation(s)",
                        violations.len()
                    ),
                ));
            }
            let metrics = route::evaluate_adaptive_sequence(
                &preserved,
                &source_route_tracks,
                &learned_matrix,
                seed_limit,
                learned_percent,
            )
            .map_err(|error| {
                CommandFailure::new("PRESERVED_ROUTE_SCORING_FAILED", error.to_string())
            })?;
            (
                preserved,
                "preserve-order",
                metrics.objective,
                "rayon-candidates-indexed",
            )
        }
        _ => unreachable!("bridge route policy is checked before analysis"),
    };
    timings.record("route_search", started.elapsed());
    progress.update(
        "route_search",
        "Base route prepared",
        Some(base_route_total_tasks),
        Some(base_route_total_tasks),
    );
    let selected_library_route = selected_local_route
        .iter()
        .map(|index| source_library_indices[*index])
        .collect::<Vec<_>>();
    let selected_track_ids = route_track_ids(&selected_local_route, &request.source_tracks);

    progress.update(
        "candidate_preparation",
        "Preparing bridge candidate pool",
        None,
        None,
    );
    let started = Instant::now();
    let genre_reference_indices = history_library_indices
        .iter()
        .chain(source_library_indices.iter())
        .copied()
        .collect::<Vec<_>>();
    let candidate_genre_filter = CandidateGenreFilter::prepare(
        &request.candidate_policy.genre,
        &library,
        &genre_reference_indices,
    )?;
    let mut eligible_candidates = Vec::with_capacity(library.len());
    let mut adjacent_reference_candidates = Vec::with_capacity(library.len());
    let mut genre_excluded_count = 0usize;
    let mut christmas_excluded_count = 0usize;
    for (index, metadata) in library.metadata.iter().enumerate() {
        if local_candidate_rows
            .as_ref()
            .is_some_and(|rows| !rows.contains(&metadata.row_id))
        {
            continue;
        }
        adjacent_reference_candidates.push(index);
        let route_track = library.track(index);
        if source_files.contains(&metadata.file)
            || source_identities
                .get(&route_track.artist_key)
                .is_some_and(|titles| titles.contains(metadata.title_key.as_str()))
        {
            continue;
        }
        match candidate_genre_filter.rejection_reason(&metadata.genres) {
            Some(bliss_mixer_core::genre::GenreRejection::Genre) => {
                genre_excluded_count += 1;
            }
            Some(bliss_mixer_core::genre::GenreRejection::Christmas) => {
                christmas_excluded_count += 1;
            }
            None => {
                eligible_candidates.push(index);
            }
        }
    }
    let semantic_candidate_lookup = semantic::CandidateLookup::from_library_candidates(
        &semantic_bundle,
        eligible_candidates.iter().map(|index| {
            let metadata = library.metadata(*index);
            let route_track = library.track(*index);
            (
                *index,
                metadata.row_id,
                metadata.title_key.as_str(),
                route_track.artist_key.as_str(),
            )
        }),
    );
    let materialize_semantic_candidates = request.extension.mode == "exact_count"
        && (request.extension.allow_opening_track.unwrap_or(false)
            || request.extension.allow_closing_track.unwrap_or(false));
    let semantic_candidates = if materialize_semantic_candidates {
        eligible_candidates
            .iter()
            .map(|index| candidate_semantic_identity(*index, &library))
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let mut bridge_track_storage = library.tracks.clone();
    for (library_index, source_track) in source_library_indices
        .iter()
        .copied()
        .zip(source_route_tracks.iter())
    {
        bridge_track_storage[library_index].artist_key = source_track.artist_key.clone();
        bridge_track_storage[library_index].artist_repeat_keys =
            source_track.artist_repeat_keys.clone();
        bridge_track_storage[library_index].album_key = source_track.album_key.clone();
    }
    let bridge_tracks = bridge_track_storage.as_slice();
    let bridge_config = bridge::BridgeConfig {
        seed_limit,
        learned_percent,
        artist_window: request.repeat_windows.artist,
        album_window: request.repeat_windows.album,
        max_leg_percentile: if request.extension.mode == "destination_route" {
            trigger_percentile.unwrap_or(bridge::DEFAULT_MAX_LEG_PERCENTILE)
        } else {
            bridge::DEFAULT_MAX_LEG_PERCENTILE
        },
        max_detour_percentile: bridge::DEFAULT_MAX_DETOUR_PERCENTILE,
        gap_context_mode: match request.extension.gap_context_mode.as_deref() {
            Some("frozen") => bridge::GapContextMode::Frozen,
            Some("rolling") | None => bridge::GapContextMode::Rolling,
            Some(_) => unreachable!("gap context mode was validated"),
        },
    };
    let destination_route = request.extension.mode == "destination_route";
    let destination_rejoins_queue = destination_route && request.route.rejoin_track_id.is_some();
    let destination_block_len = if destination_route {
        destination_block_ids(&request.route).len()
    } else {
        0
    };
    let destination_route_start_position = selected_library_route
        .len()
        .saturating_sub(1 + destination_block_len + usize::from(destination_rejoins_queue));
    let destination_first_position = destination_route_start_position + 1;
    let destination_last_position =
        destination_first_position.saturating_add(destination_block_len.saturating_sub(1));
    let destination_start_anchor =
        destination_route.then(|| selected_library_route[destination_route_start_position]);
    let destination_first_anchor =
        destination_route.then(|| selected_library_route[destination_first_position]);
    let destination_last_anchor =
        destination_route.then(|| selected_library_route[destination_last_position]);
    let destination_rejoin_anchor =
        destination_rejoins_queue.then(|| selected_library_route[destination_last_position + 1]);
    let static_destination_matrix = if destination_route {
        Some(static_weight_matrix(&request)?)
    } else {
        None
    };
    let static_distance_index = static_destination_matrix
        .as_ref()
        .map(|(matrix, _)| FixedMatrixDistanceIndex::new(bridge_tracks, matrix));
    let learned_distance_index = (destination_route
        && request.scoring.algorithm == "adaptive"
        && request.artifacts.learned_matrix.is_some())
    .then(|| FixedMatrixDistanceIndex::new(bridge_tracks, &learned_matrix));
    let mut adaptive_algorithm = None;
    let mut adaptive_seed_track_ids = Vec::new();
    let mut adaptive_variance_failure = None;
    let mut adaptive_fallback_reason = None;
    let adaptive_context_matrix = if destination_route && request.scoring.algorithm == "adaptive" {
        let left = selected_library_route[destination_route_start_position];
        let left_track_id = selected_track_ids[destination_route_start_position].clone();
        let mut context = history_library_indices
            .iter()
            .copied()
            .zip(request.history_tracks.iter().map(|track| track.id.clone()))
            .collect::<Vec<_>>();
        context.push((left, left_track_id));
        let context_start = context.len().saturating_sub(seed_limit);
        let context = &context[context_start..];
        adaptive_seed_track_ids = context
            .iter()
            .map(|(_, track_id)| track_id.clone())
            .collect();
        let seed_features = context
            .iter()
            .map(|(index, _)| bridge_tracks[*index].features)
            .collect::<Vec<_>>();
        let configured_learned_matrix = request
            .artifacts
            .learned_matrix
            .as_ref()
            .map(|_| &learned_matrix);
        let selection = select_adaptive_matrix(
            &seed_features,
            configured_learned_matrix,
            adaptive.learned_percent,
        )
        .map_err(|error| CommandFailure::new("ADAPTIVE_SETTINGS_INVALID", error.to_string()))?;
        adaptive_algorithm = Some(selection.algorithm.to_string());
        adaptive_variance_failure = selection.variance_failure;
        if selection.matrix.is_none() {
            adaptive_fallback_reason = Some(if seed_features.len() < 2 {
                "fewer-than-two-analyzed-seeds-and-no-learned-matrix".to_owned()
            } else {
                "variance-matrix-unavailable-and-no-learned-matrix".to_owned()
            });
        }
        selection.matrix.map(|matrix| {
            let hash = if matches!(
                selection.algorithm,
                AdaptiveAlgorithm::LearnedMatrix
                    | AdaptiveAlgorithm::Blended {
                        learned_percent: 100
                    }
            ) {
                scoring_matrix_sha256.clone()
            } else {
                contextual_matrix_sha256(&matrix)
            };
            (matrix, hash)
        })
    } else {
        None
    };
    let adaptive_distance_index = adaptive_context_matrix
        .as_ref()
        .map(|(matrix, _)| FixedMatrixDistanceIndex::new(bridge_tracks, matrix));
    let destination_distance_selection = if destination_route {
        let direct_edges = destination_boundary_edges(
            &selected_library_route,
            destination_start_anchor.expect("destination route has a start anchor"),
            destination_first_anchor.expect("destination route has a first destination anchor"),
            destination_last_anchor.expect("destination route has a last destination anchor"),
            destination_rejoin_anchor,
        )?;
        let static_index = static_distance_index
            .as_ref()
            .expect("destination routes always construct the Static distance index");
        let static_quality = static_index
            .evaluate_edges(direct_edges.iter().copied(), &adjacent_reference_candidates)?;
        let learned_quality = learned_distance_index
            .as_ref()
            .map(|index| {
                index.evaluate_edges(direct_edges.iter().copied(), &adjacent_reference_candidates)
            })
            .transpose()?;
        let static_hash = static_destination_matrix
            .as_ref()
            .expect("destination routes always construct the Static matrix")
            .1
            .clone();
        let adaptive_quality = adaptive_distance_index
            .as_ref()
            .map(|index| {
                index.evaluate_edges(direct_edges.iter().copied(), &adjacent_reference_candidates)
            })
            .transpose()?;
        let (selected_role, selected_hash, selected_quality, policy) =
            if let (Some((_, hash)), Some(quality)) =
                (adaptive_context_matrix.as_ref(), adaptive_quality.as_ref())
            {
                (
                    DestinationMatrixRole::AdaptiveContext,
                    hash.clone(),
                    quality.clone(),
                    "configured-adaptive-with-blissmixer-fallback",
                )
            } else {
                (
                    DestinationMatrixRole::Static,
                    static_hash.clone(),
                    static_quality.clone(),
                    if request.scoring.algorithm == "adaptive" {
                        "configured-adaptive-with-blissmixer-fallback"
                    } else {
                        "configured-static"
                    },
                )
            };
        let mut direct_edge_models = Vec::new();
        let mut push_direct =
            |role: DestinationMatrixRole, hash: String, quality: &AdjacentRouteQuality| {
                if direct_edge_models
                    .iter()
                    .any(|model: &DestinationDirectModelArtifact| model.matrix_sha256 == hash)
                {
                    return;
                }
                direct_edge_models.push(DestinationDirectModelArtifact {
                    matrix_role: role.as_str(),
                    matrix_sha256: hash,
                    distance: quality.worst_transition,
                    source_relative_percentile: quality.worst_percentile,
                });
            };
        if let (Some((_, hash)), Some(quality)) =
            (adaptive_context_matrix.as_ref(), adaptive_quality.as_ref())
        {
            push_direct(
                DestinationMatrixRole::AdaptiveContext,
                hash.clone(),
                quality,
            );
        }
        push_direct(DestinationMatrixRole::Static, static_hash, &static_quality);
        if let Some(quality) = learned_quality.as_ref() {
            push_direct(
                DestinationMatrixRole::Learned,
                scoring_matrix_sha256.clone(),
                quality,
            );
        }
        let caution = request
            .extension
            .direct_transition_caution
            .as_deref()
            .unwrap_or("normal");
        let disagreement = destination_model_disagreement(
            selected_quality.worst_percentile,
            direct_edge_models
                .iter()
                .filter(|model| model.matrix_sha256 != selected_hash)
                .map(|model| model.source_relative_percentile),
        );
        Some((
            selected_role,
            selected_hash,
            selected_quality,
            DestinationModelSelectionArtifact {
                direct_transition_caution: caution.to_owned(),
                model_disagreement_percentile: disagreement,
                disagreement_triggered_search: cautious_disagreement_trigger(caution, disagreement),
                policy,
                selected_matrix_role: selected_role.as_str(),
                adaptive_algorithm: adaptive_algorithm.clone(),
                adaptive_seed_track_ids: adaptive_seed_track_ids.clone(),
                adaptive_seed_limit: seed_limit,
                configured_learned_percent: adaptive.learned_percent,
                adaptive_variance_failure: adaptive_variance_failure.clone(),
                fallback_reason: adaptive_fallback_reason.clone(),
                direct_edge_models,
            },
        ))
    } else {
        None
    };
    let distance_index = destination_distance_selection
        .as_ref()
        .map(|(selected_role, _, _, _)| match selected_role {
            DestinationMatrixRole::AdaptiveContext => adaptive_distance_index
                .as_ref()
                .expect("the adaptive-context destination role has a distance index"),
            DestinationMatrixRole::Learned => learned_distance_index
                .as_ref()
                .expect("the learned destination role has a distance index"),
            DestinationMatrixRole::Static => static_distance_index
                .as_ref()
                .expect("the Static destination role has a distance index"),
        });
    timings.record("candidate_preparation", started.elapsed());
    progress.update(
        "candidate_preparation",
        format!(
            "Prepared {} eligible bridge candidates",
            eligible_candidates.len()
        ),
        Some(eligible_candidates.len()),
        Some(library.len()),
    );
    progress.update(
        "frozen_reference",
        "Building frozen bridge reference distribution",
        None,
        None,
    );
    let started = Instant::now();
    let mut reference = bridge::build_frozen_reference(
        &selected_library_route,
        &selected_library_route,
        bridge_tracks,
        &learned_matrix,
        &bridge_config,
    )
    .map_err(|error| CommandFailure::new("BRIDGE_SCORING_FAILED", error.to_string()))?;
    // Destination routes judge only the generated boundaries around an
    // immutable target. Album-internal transitions must therefore never shape
    // their acceptance reference. Other two-track sources also need the local
    // library because one self-referential distance cannot form a percentile
    // distribution.
    if destination_route || reference.len() < 2 {
        let mut library_reference_candidates = eligible_candidates.clone();
        library_reference_candidates.extend(selected_library_route.iter().copied());
        library_reference_candidates.sort_unstable();
        library_reference_candidates.dedup();
        reference = if let Some(distance_index) = distance_index.as_ref() {
            let left = selected_library_route[destination_route_start_position];
            bridge::FrozenReference::from_distances(
                library_reference_candidates
                    .par_iter()
                    .copied()
                    .filter(|candidate| *candidate != left)
                    .map(|candidate| distance_index.distance(left, candidate))
                    .collect(),
            )
        } else {
            bridge::build_frozen_reference(
                &selected_library_route,
                &library_reference_candidates,
                bridge_tracks,
                &learned_matrix,
                &bridge_config,
            )
        }
        .map_err(|error| CommandFailure::new("BRIDGE_SCORING_FAILED", error.to_string()))?;
    }
    timings.record("frozen_reference", started.elapsed());
    progress.update(
        "frozen_reference",
        format!(
            "Built frozen reference with {} pairwise distances",
            reference.len()
        ),
        Some(reference.len()),
        None,
    );

    let mut shortlist_elapsed = Duration::ZERO;
    let mut semantic_selection_elapsed = Duration::ZERO;
    let mut strict_scoring_elapsed = Duration::ZERO;
    let mut gaps = Vec::with_capacity(selected_library_route.len() - 1);
    let mut preview_gaps = Vec::with_capacity(selected_library_route.len() - 1);
    let mut semantic_assisted = false;
    let mut guidance_signal_count = 0_usize;
    let mut guidance_contributions_by_gap =
        HashMap::<usize, BTreeMap<usize, Vec<guidance::AppliedGuidanceContribution>>>::new();
    let gap_positions = if request.extension.mode == "fixed_source_extension" {
        Vec::new()
    } else if destination_route {
        let mut positions = vec![destination_first_position];
        if destination_rejoins_queue {
            positions.push(destination_last_position + 1);
        }
        positions
    } else {
        (1..selected_library_route.len()).collect::<Vec<_>>()
    };
    let gap_total = gap_positions.len();
    progress.update(
        "gap_candidate_scoring",
        if gap_total == 0 {
            "Skipping individual gap scoring for fixed-source extension".to_owned()
        } else {
            format!("Scoring bridge candidates for {gap_total} source transitions")
        },
        Some(0),
        Some(gap_total),
    );
    for (gap_index, position) in gap_positions.into_iter().enumerate() {
        let gap = bridge::evaluate_gap(
            &selected_library_route,
            position,
            bridge_tracks,
            &learned_matrix,
            &bridge_config,
            &reference,
        )
        .map_err(|error| CommandFailure::new("BRIDGE_SCORING_FAILED", error.to_string()))?;
        let destination_leg = gap_index;
        let (direct_distance, direct_percentile) = destination_distance_selection
            .as_ref()
            .map(|(_, _, quality, _)| {
                let leg = quality
                    .legs
                    .get(destination_leg)
                    .expect("the destination direct route contains every locked edge");
                (leg.2, leg.3)
            })
            .unwrap_or((gap.direct_distance, gap.direct_percentile));
        let left_source_index = selected_local_route[position - 1];
        let right_source_index = selected_local_route[position];
        let semantic_started = Instant::now();
        let mut gap_semantics = semantic::select_gap_candidate_matches(
            &semantic_bundle,
            &source_semantic_identities[left_source_index],
            &source_semantic_identities[right_source_index],
            &all_semantic_identities,
            &semantic_candidate_lookup,
        );
        semantic_selection_elapsed += semantic_started.elapsed();
        semantic_assisted |= gap_semantics.pool != semantic::SemanticPool::BlissOnly;
        let semantic_candidate_count = eligible_candidates.len();
        let shortlist_started = Instant::now();
        let mut acoustic_candidate_order = Vec::new();
        if !eligible_candidates.is_empty() {
            let baseline_acoustic_limit = eligible_candidates.len().min(shortlist_limit);
            // Last.fm target shares use the same minimum 10x Bliss-derived
            // candidate opportunity as DSTM.  A caller's larger acoustic
            // shortlist remains intact; guidance still cannot admit a track
            // outside this Bliss-selected population.
            let target_acoustic_limit = retained_candidate_limit.saturating_mul(10);
            let acoustic_limit = if guidance_weights.has_target_shares() {
                baseline_acoustic_limit.max(target_acoustic_limit)
            } else {
                baseline_acoustic_limit
            }
            .min(eligible_candidates.len());
            let acoustic = if let Some(distance_index) = distance_index.as_ref() {
                distance_index.destination_prefilter(
                    selected_library_route[position - 1],
                    selected_library_route[position],
                    &eligible_candidates,
                    acoustic_limit,
                )
            } else {
                bridge::shortlist_candidates(
                    &selected_library_route,
                    position,
                    &eligible_candidates,
                    acoustic_limit,
                    bridge::ShortlistScoringContext {
                        tracks: bridge_tracks,
                        learned_matrix: &learned_matrix,
                        config: &bridge_config,
                        reference: &reference,
                    },
                )
                .map_err(|error| {
                    CommandFailure::new("BRIDGE_SHORTLIST_FAILED", error.to_string())
                })?
            };
            acoustic_candidate_order = acoustic;
            let selected = acoustic_candidate_order
                .iter()
                .copied()
                .collect::<HashSet<_>>();
            gap_semantics
                .candidates
                .retain(|candidate| selected.contains(&candidate.candidate));
            let semantic_selected = gap_semantics
                .candidates
                .iter()
                .map(|candidate| candidate.candidate)
                .collect::<HashSet<_>>();
            for candidate in selected {
                if !semantic_selected.contains(&candidate) {
                    gap_semantics.candidates.push(semantic::CandidateSemantics {
                        candidate,
                        tier: semantic::SemanticTier::BlissOnly,
                        evidence: Vec::new(),
                    });
                }
            }
        }
        shortlist_elapsed += shortlist_started.elapsed();
        let shortlisted_candidate_count = gap_semantics.candidates.len();
        if acoustic_candidate_order.is_empty() {
            acoustic_candidate_order = gap_semantics
                .candidates
                .iter()
                .map(|candidate| candidate.candidate)
                .collect();
            acoustic_candidate_order.sort_unstable();
        }
        let mut guidance_runtime = GuidanceRuntime {
            host: guidance_host,
            library: &library,
            candidate_identities: &candidate_identities,
            weights: &guidance_weights,
        };
        let guidance_batch = score_guidance_for_gap(
            &mut guidance_runtime,
            &request.job_id,
            &request.source_tracks[left_source_index].id,
            &request.source_tracks[right_source_index].id,
            &acoustic_candidate_order,
        );
        guidance_signal_count += guidance_batch.observed as usize;
        let guidance_adjustments = guidance_batch.adjustment_by_candidate;
        let guidance_contributions = guidance_batch.contributions_by_candidate;
        let guidance_target_weights = guidance_weights
            .target_share_weights(&acoustic_candidate_order, &guidance_contributions);
        guidance_contributions_by_gap.insert(position, guidance_contributions.clone());
        preview_gaps.push(preview::AutomaticGap {
            original_position: position,
            left: selected_library_route[position - 1],
            right: selected_library_route[position],
            direct_distance,
            direct_percentile,
            semantics: gap_semantics.clone(),
            guidance_adjustments: guidance_adjustments.clone(),
            guidance_target_weights: guidance_target_weights.clone(),
        });
        let semantics_by_candidate = gap_semantics
            .candidates
            .iter()
            .map(|candidate| (candidate.candidate, candidate))
            .collect::<HashMap<_, _>>();
        let gap_candidate_indices = gap_semantics
            .candidates
            .iter()
            .map(|candidate| candidate.candidate)
            .collect::<Vec<_>>();
        let scoring_started = Instant::now();
        let mut evaluations = bridge::rank_candidates(
            &selected_library_route,
            position,
            &gap_candidate_indices,
            bridge_tracks,
            &learned_matrix,
            &bridge_config,
            &reference,
        )
        .map_err(|error| CommandFailure::new("BRIDGE_SCORING_FAILED", error.to_string()))?;
        strict_scoring_elapsed += scoring_started.elapsed();
        preview::sort_guided_evaluations(
            &mut evaluations,
            &guidance_adjustments,
            &guidance_target_weights,
        );
        let accepted_candidate_count = evaluations
            .iter()
            .filter(|candidate| candidate.accepted)
            .count();
        let repeat_rejected_count = evaluations
            .iter()
            .filter(|candidate| !candidate.repeat_safe)
            .count();
        let acoustic_rejected_count =
            evaluations.len() - accepted_candidate_count - repeat_rejected_count;
        let accepted_candidates = evaluations
            .iter()
            .filter(|candidate| candidate.accepted)
            .take(retained_candidate_limit)
            .map(|candidate| {
                bridge_candidate_artifact(
                    candidate,
                    semantics_by_candidate[&candidate.candidate],
                    guidance_contributions
                        .get(&candidate.candidate)
                        .cloned()
                        .unwrap_or_default(),
                    &library,
                )
            })
            .collect();
        gaps.push(BridgeGapArtifact {
            position,
            left_track_id: selected_track_ids[position - 1].clone(),
            right_track_id: selected_track_ids[position].clone(),
            direct_distance,
            direct_percentile,
            triggering: trigger_percentile.map(|threshold| direct_percentile > threshold),
            semantic_pool: gap_semantics.pool,
            semantic_candidate_count,
            semantic_excluded_count: eligible_candidates.len() - semantic_candidate_count,
            shortlisted_candidate_count: (shortlisted_candidate_count < semantic_candidate_count)
                .then_some(shortlisted_candidate_count),
            acoustic_shortlist_excluded_count: (shortlisted_candidate_count
                < semantic_candidate_count)
                .then_some(semantic_candidate_count - shortlisted_candidate_count),
            evaluated_candidate_count: evaluations.len(),
            accepted_candidate_count,
            repeat_rejected_count,
            acoustic_rejected_count,
            accepted_candidates,
        });
        progress.update(
            "gap_candidate_scoring",
            format!(
                "Scored transition {}/{}: {} shortlisted, {} accepted",
                gap_index + 1,
                gap_total,
                shortlisted_candidate_count,
                accepted_candidate_count,
            ),
            Some(gap_index + 1),
            Some(gap_total),
        );
    }
    timings.record("gap_semantic_selection", semantic_selection_elapsed);
    timings.record("gap_candidate_shortlisting", shortlist_elapsed);
    timings.record("gap_candidate_scoring", strict_scoring_elapsed);

    let original_ids_by_library = selected_local_route
        .iter()
        .zip(selected_library_route.iter())
        .map(|(source_index, library_index)| {
            (
                *library_index,
                request.source_tracks[*source_index].id.clone(),
            )
        })
        .collect::<HashMap<_, _>>();
    let sequence_artifact = |route: &[usize]| {
        route
            .iter()
            .enumerate()
            .map(|(position, library_index)| {
                if let Some(track_id) = original_ids_by_library.get(library_index) {
                    PreviewSequenceEntryArtifact {
                        position,
                        kind: "original",
                        track_id: track_id.clone(),
                    }
                } else {
                    PreviewSequenceEntryArtifact {
                        position,
                        kind: "bridge",
                        track_id: bridge_candidate_id(library.metadata(*library_index).row_id),
                    }
                }
            })
            .collect::<Vec<_>>()
    };
    let started = Instant::now();
    let no_spacing_needed_for_smoothing = if request.extension.mode == "automatic_improvement"
        && request.extension.satisfy_repeat_windows == Some(true)
        && request.extension.smooth_transitions == Some(true)
    {
        multi_gap::minimum_repeat_spacing_additions(
            &selected_library_route,
            bridge_tracks,
            request.repeat_windows.artist,
            request.repeat_windows.album,
            request.repeat_windows.track,
        )
        .map_err(|error| CommandFailure::new("REPEAT_WINDOW_REPAIR_NOT_FOUND", error.to_string()))?
            == 0
    } else {
        false
    };
    let selection_preview = match request.extension.mode.as_str() {
        "automatic" | "automatic_improvement"
            if request.extension.mode == "automatic"
                || request.extension.satisfy_repeat_windows != Some(true)
                || no_spacing_needed_for_smoothing =>
        {
            progress.update(
                "bridge_selection",
                format!(
                    "Selecting up to {} automatic additions",
                    max_added_tracks.unwrap_or(0)
                ),
                None,
                None,
            );
            let max_added_tracks =
                max_added_tracks.expect("automatic request has a validated bridge budget");
            let trigger_percentile =
                trigger_percentile.expect("automatic request has a validated trigger");
            let selection = preview::select_automatic_bridges(
                &selected_library_route,
                &preview_gaps,
                &preview::AutomaticSelectionConfig {
                    max_added_tracks,
                    trigger_percentile,
                    variation_percent: request.selection.variation_percent,
                    generation_seed: request.selection.generation_seed,
                },
                bridge_tracks,
                &learned_matrix,
                &bridge_config,
                &reference,
            )
            .map_err(|error| CommandFailure::new("BRIDGE_PREVIEW_FAILED", error.to_string()))?;
            let preview_decisions = selection
                .decisions
                .iter()
                .map(|decision| PreviewDecisionArtifact {
                    original_position: decision.original_position,
                    route_position: decision.route_position,
                    left_track_id: original_ids_by_library[&decision.left].clone(),
                    right_track_id: original_ids_by_library[&decision.right].clone(),
                    direct_distance: decision.direct_distance,
                    direct_percentile: decision.direct_percentile,
                    triggering: decision.direct_percentile > trigger_percentile,
                    semantic_pool: decision.semantic_pool,
                    reason: decision.reason,
                    selected_bridge: decision.selected.as_ref().map(|selected| {
                        bridge_candidate_artifact(
                            &selected.evaluation,
                            &selected.semantics,
                            guidance_contributions_by_gap
                                .get(&decision.original_position)
                                .and_then(|candidates| {
                                    candidates.get(&selected.evaluation.candidate)
                                })
                                .cloned()
                                .unwrap_or_default(),
                            &library,
                        )
                    }),
                })
                .collect::<Vec<_>>();
            let added_track_count = selection.final_route.len() - selected_library_route.len();
            let unique_membership = selection.final_route.iter().collect::<HashSet<_>>().len()
                == selection.final_route.len();
            let original_subsequence_preserved = selection
                .final_route
                .iter()
                .filter(|index| original_ids_by_library.contains_key(index))
                .eq(selected_library_route.iter());
            if request.extension.mode == "automatic_improvement" {
                let repeat_windows_satisfied =
                    route::repeat_violations(&selection.final_route, bridge_tracks, &route_config)
                        .is_empty();
                if !repeat_windows_satisfied {
                    return Err(CommandFailure::new(
                        "AUTOMATIC_IMPROVEMENT_REPEAT_CONFLICT",
                        "the final route does not satisfy the configured repeat windows",
                    ));
                }
                SelectionPreviewArtifact::AutomaticImprovement(
                    AutomaticImprovementSelectionArtifact {
                        mode: "automatic_improvement",
                        processing_order: "spacing-then-smoothing",
                        max_added_tracks,
                        added_track_count,
                        spacing_additions: 0,
                        smoothing_additions: added_track_count,
                        original_subsequence_preserved,
                        unique_membership,
                        repeat_windows_satisfied,
                        minimum_spacing_selected: true,
                        addition_reasons: preview_decisions
                            .iter()
                            .filter_map(|decision| {
                                decision.selected_bridge.as_ref().map(|bridge| {
                                    AutomaticImprovementAdditionReason {
                                        candidate_id: bridge.candidate_id.clone(),
                                        reason: "smoothing",
                                    }
                                })
                            })
                            .collect(),
                        final_sequence: sequence_artifact(&selection.final_route),
                        decisions: preview_decisions,
                    },
                )
            } else {
                SelectionPreviewArtifact::Automatic(AutomaticSelectionArtifact {
                    mode: "automatic",
                    processing_order: "left-to-right-original-gaps",
                    max_added_tracks,
                    added_track_count,
                    original_subsequence_preserved,
                    unique_membership,
                    final_sequence: sequence_artifact(&selection.final_route),
                    decisions: preview_decisions,
                })
            }
        }
        "fixed_gap_count" => {
            let tracks_per_gap = request.extension.tracks_per_gap.ok_or_else(|| {
                CommandFailure::new(
                    "FIXED_GAP_COUNT_INVALID",
                    "fixed_gap_count requires extension.tracks_per_gap",
                )
            })?;
            let gap_count = selected_library_route.len().saturating_sub(1);
            let requested_added_tracks =
                tracks_per_gap.checked_mul(gap_count).ok_or_else(|| {
                    CommandFailure::new(
                        "FIXED_GAP_COUNT_TOO_LARGE",
                        "the derived fixed-gap addition count overflows",
                    )
                })?;
            let final_count = selected_library_route
                .len()
                .checked_add(requested_added_tracks)
                .ok_or_else(|| {
                    CommandFailure::new(
                        "FIXED_GAP_COUNT_TOO_LARGE",
                        "the derived fixed-gap final track count overflows",
                    )
                })?;
            if !(1..=8).contains(&tracks_per_gap) {
                return Err(CommandFailure::new(
                    "FIXED_GAP_COUNT_INVALID",
                    "tracks_per_gap must be between one and eight",
                ));
            }
            if final_count > 500 {
                return Err(CommandFailure::new(
                    "FIXED_GAP_COUNT_TOO_LARGE",
                    format!(
                        "{tracks_per_gap} bridges in each of {gap_count} gaps would create {final_count} tracks; the maximum is 500"
                    ),
                ));
            }
            let unique_candidates = preview_gaps
                .iter()
                .flat_map(|gap| {
                    gap.semantics
                        .candidates
                        .iter()
                        .map(|candidate| candidate.candidate)
                })
                .collect::<HashSet<_>>()
                .len();
            if unique_candidates < requested_added_tracks {
                return Err(CommandFailure::new(
                    "FIXED_GAP_INSUFFICIENT_CANDIDATES",
                    format!(
                        "the fixed-gap plan needs {requested_added_tracks} unique additions but only {unique_candidates} eligible candidates are available"
                    ),
                ));
            }
            progress.update(
                "bridge_selection",
                format!(
                    "Planning exactly {tracks_per_gap} bridges in each of {gap_count} source gaps"
                ),
                Some(0),
                Some(gap_count),
            );
            let fixed_gap_progress = Arc::new(Mutex::new(FixedGapProgressSnapshot {
                phase: multi_gap::FixedGapProgressPhase::Searching,
                gap: 1,
                total_gaps: gap_count,
                completed_gaps: 0,
                evaluated_states: 0,
                retained_states: 1,
                addition_budget: None,
                maximum_addition_budget: None,
                path_progress: None,
            }));
            let heartbeat_progress = Arc::clone(&fixed_gap_progress);
            let heartbeat = progress.dynamic_counted_heartbeat(
                "bridge_selection",
                Duration::from_secs(2),
                move || {
                    heartbeat_progress
                        .lock()
                        .map(|snapshot| snapshot.update())
                        .unwrap_or_else(|_| ProgressHeartbeatUpdate {
                            message: "Planning bridges across source gaps".to_owned(),
                            current: Some(0),
                            total: Some(gap_count),
                        })
                },
            );
            let progress_writer = Arc::clone(&fixed_gap_progress);
            let selection = preview::select_fixed_gap_count_bridges_with_progress(
                &selected_library_route,
                &preview_gaps,
                &preview::FixedGapCountConfig {
                    tracks_per_gap,
                    candidate_limit: retained_candidate_limit,
                    beam_width: EXACT_COUNT_BEAM_WIDTH,
                    alternatives_per_gap: EXACT_COUNT_BEAM_WIDTH.min(16),
                    variation_percent: request.selection.variation_percent,
                    generation_seed: request.selection.generation_seed,
                },
                preview::FixedGapScoringContext {
                    tracks: bridge_tracks,
                    learned_matrix: &learned_matrix,
                    config: &bridge_config,
                    reference: &reference,
                },
                move |event| {
                    if let Ok(mut snapshot) = progress_writer.lock() {
                        *snapshot = FixedGapProgressSnapshot {
                            phase: event.phase,
                            gap: event.gap,
                            total_gaps: event.total_gaps,
                            completed_gaps: event.completed_gaps,
                            evaluated_states: event.evaluated_states,
                            retained_states: event.retained_states,
                            addition_budget: event.addition_budget,
                            maximum_addition_budget: event.maximum_addition_budget,
                            path_progress: event.path_progress,
                        };
                    }
                },
            );
            drop(heartbeat);
            let selection = selection.map_err(|error| {
                CommandFailure::new("FIXED_GAP_ROUTE_NOT_FOUND", error.to_string())
            })?;
            let final_route = selection.final_route.as_ref().ok_or_else(|| {
                CommandFailure::new(
                    "FIXED_GAP_ROUTE_NOT_FOUND",
                    "the global fixed-gap search returned no complete route",
                )
            })?;
            selected_route_objective = route::evaluate_adaptive_sequence(
                final_route,
                bridge_tracks,
                &learned_matrix,
                bridge_config.seed_limit,
                bridge_config.learned_percent,
            )
            .map_err(|error| CommandFailure::new("FIXED_GAP_ROUTE_NOT_FOUND", error.to_string()))?
            .objective;
            let decisions = selection
                .decisions
                .iter()
                .map(|decision| ExactPreviewDecisionArtifact {
                    original_position: decision.original_position,
                    route_position: decision.route_position,
                    left_track_id: original_ids_by_library[&decision.left].clone(),
                    right_track_id: original_ids_by_library[&decision.right].clone(),
                    direct_distance: decision.direct_distance,
                    direct_percentile: decision.direct_percentile,
                    semantic_pool: decision.semantic_pool,
                    reason: decision.reason,
                    selected_bridge: decision.selected.as_ref().map(|selected| {
                        bridge_candidate_artifact(
                            &selected.evaluation,
                            &selected.semantics,
                            guidance_contributions_by_gap
                                .get(&decision.original_position)
                                .and_then(|candidates| {
                                    candidates.get(&selected.evaluation.candidate)
                                })
                                .cloned()
                                .unwrap_or_default(),
                            &library,
                        )
                    }),
                })
                .collect::<Vec<_>>();
            semantic_assisted |= decisions.iter().any(|decision| {
                decision
                    .selected_bridge
                    .as_ref()
                    .is_some_and(|bridge| !bridge.semantic_evidence.is_empty())
            });
            let original_subsequence_preserved = final_route
                .iter()
                .filter(|index| original_ids_by_library.contains_key(index))
                .eq(selected_library_route.iter());
            let unique_membership =
                final_route.iter().collect::<HashSet<_>>().len() == final_route.len();
            let no_endpoint_tracks = final_route.first() == selected_library_route.first()
                && final_route.last() == selected_library_route.last();
            let every_gap_exact_count = (1..=gap_count).all(|position| {
                decisions
                    .iter()
                    .filter(|decision| {
                        decision.original_position == position
                            && decision.reason == preview::DecisionReason::Selected
                    })
                    .count()
                    == tracks_per_gap
            });
            let repeat_windows_satisfied = route::repeat_violations(
                final_route,
                bridge_tracks,
                &route::SearchConfig {
                    seed_limit: bridge_config.seed_limit,
                    learned_percent: bridge_config.learned_percent,
                    deterministic_seed: request.selection.generation_seed,
                    restart_count: 0,
                    artist_window: bridge_config.artist_window,
                    album_window: bridge_config.album_window,
                },
            )
            .is_empty();
            if !(original_subsequence_preserved
                && unique_membership
                && no_endpoint_tracks
                && every_gap_exact_count
                && repeat_windows_satisfied)
            {
                return Err(CommandFailure::new(
                    "FIXED_GAP_ROUTE_NOT_FOUND",
                    "the completed route failed its independent fixed-gap acceptance proof",
                ));
            }
            progress.update(
                "bridge_selection",
                format!(
                    "Planned {requested_added_tracks} bridges across all {gap_count} source gaps"
                ),
                Some(gap_count),
                Some(gap_count),
            );
            SelectionPreviewArtifact::FixedGapCount(Box::new(FixedGapCountSelectionArtifact {
                mode: "fixed_gap_count",
                processing_order: "global-fixed-gap-beam-search",
                source_track_count: selected_library_route.len(),
                source_gap_count: gap_count,
                tracks_per_gap,
                requested_added_tracks,
                feasible: true,
                added_track_count: requested_added_tracks,
                no_endpoint_tracks,
                original_subsequence_preserved,
                unique_membership,
                every_gap_exact_count,
                repeat_windows_satisfied,
                final_sequence: sequence_artifact(final_route),
                decisions,
                search: ExactSearchArtifact {
                    beam_width: EXACT_COUNT_BEAM_WIDTH,
                    search_effort: None,
                    candidate_limit: retained_candidate_limit,
                    max_tracks_per_gap: tracks_per_gap,
                    evaluated_states: selection.stats.evaluated_states,
                    retained_states: selection.stats.retained_states,
                    maximum_additions_found: requested_added_tracks,
                    structural_upper_bound: requested_added_tracks,
                },
            }))
        }
        "repeat_window_repair" | "automatic_improvement" => 'spacing: {
            let max_added_tracks = request.extension.max_added_tracks.ok_or_else(|| {
                CommandFailure::new(
                    "REPEAT_WINDOW_REPAIR_BUDGET_REQUIRED",
                    "repeat_window_repair requires extension.max_added_tracks",
                )
            })?;
            if max_added_tracks == 0 && request.extension.mode != "automatic_improvement" {
                return Err(CommandFailure::new(
                    "REPEAT_WINDOW_REPAIR_BUDGET_INVALID",
                    "repeat-window repair requires a positive addition budget",
                ));
            }
            let gap_count = selected_library_route.len().saturating_sub(1);
            let maximum_final_count = selected_library_route
                .len()
                .checked_add(max_added_tracks)
                .ok_or_else(|| {
                    CommandFailure::new(
                        "REPEAT_WINDOW_REPAIR_TOO_LARGE",
                        "the repeat-window repair size limit overflows",
                    )
                })?;
            if maximum_final_count > 500 {
                return Err(CommandFailure::new(
                    "REPEAT_WINDOW_REPAIR_TOO_LARGE",
                    format!(
                        "a budget of {max_added_tracks} additions could create {maximum_final_count} tracks; the maximum is 500"
                    ),
                ));
            }
            let minimum_required = multi_gap::minimum_repeat_spacing_additions(
                &selected_library_route,
                bridge_tracks,
                request.repeat_windows.artist,
                request.repeat_windows.album,
                request.repeat_windows.track,
            )
            .map_err(|error| {
                CommandFailure::new("REPEAT_WINDOW_REPAIR_NOT_FOUND", error.to_string())
            })?;
            if minimum_required == 0 {
                if request.extension.mode == "automatic_improvement" {
                    break 'spacing SelectionPreviewArtifact::AutomaticImprovement(
                        AutomaticImprovementSelectionArtifact {
                            mode: "automatic_improvement",
                            processing_order: "spacing-then-smoothing",
                            max_added_tracks,
                            added_track_count: 0,
                            spacing_additions: 0,
                            smoothing_additions: 0,
                            original_subsequence_preserved: true,
                            unique_membership: true,
                            repeat_windows_satisfied: true,
                            minimum_spacing_selected: true,
                            addition_reasons: Vec::new(),
                            final_sequence: sequence_artifact(&selected_library_route),
                            decisions: Vec::new(),
                        },
                    );
                }
                return Err(CommandFailure::new(
                    "REPEAT_WINDOW_REPAIR_NOT_NEEDED",
                    "the source route already satisfies the configured repeat windows",
                ));
            }
            if minimum_required > max_added_tracks {
                return Err(CommandFailure::new(
                    "REPEAT_WINDOW_REPAIR_BUDGET_INSUFFICIENT",
                    format!(
                        "the source repeat constraints require at least {minimum_required} additions, but the configured maximum is {max_added_tracks}"
                    ),
                ));
            }
            let unique_candidates = preview_gaps
                .iter()
                .flat_map(|gap| {
                    gap.semantics
                        .candidates
                        .iter()
                        .map(|candidate| candidate.candidate)
                })
                .collect::<HashSet<_>>()
                .len();
            if unique_candidates < minimum_required {
                return Err(CommandFailure::new(
                    "REPEAT_WINDOW_REPAIR_INSUFFICIENT_CANDIDATES",
                    format!(
                        "the repeat-window repair needs at least {minimum_required} unique additions but only {unique_candidates} eligible candidates are available"
                    ),
                ));
            }
            progress.update(
                "bridge_selection",
                format!(
                    "Searching for the minimum repeat-window repair across {gap_count} source gaps"
                ),
                Some(0),
                Some(gap_count),
            );
            let repair_progress = Arc::new(Mutex::new(FixedGapProgressSnapshot {
                phase: multi_gap::FixedGapProgressPhase::Searching,
                gap: 1,
                total_gaps: gap_count,
                completed_gaps: 0,
                evaluated_states: 0,
                retained_states: 1,
                addition_budget: Some(minimum_required),
                maximum_addition_budget: Some(max_added_tracks),
                path_progress: None,
            }));
            let heartbeat_progress = Arc::clone(&repair_progress);
            let heartbeat = progress.dynamic_counted_heartbeat(
                "bridge_selection",
                Duration::from_secs(2),
                move || {
                    heartbeat_progress
                        .lock()
                        .map(|snapshot| snapshot.update())
                        .unwrap_or_else(|_| ProgressHeartbeatUpdate {
                            message: "Repairing repeat windows across source gaps".to_owned(),
                            current: Some(0),
                            total: Some(gap_count),
                        })
                },
            );
            let progress_writer = Arc::clone(&repair_progress);
            let selection = preview::select_repeat_window_repair_with_progress(
                &selected_library_route,
                &preview_gaps,
                &preview::RepeatWindowRepairConfig {
                    max_added_tracks,
                    candidate_limit: retained_candidate_limit,
                    beam_width: EXACT_COUNT_BEAM_WIDTH,
                    alternatives_per_gap: EXACT_COUNT_BEAM_WIDTH.min(16),
                    variation_percent: request.selection.variation_percent,
                    generation_seed: request.selection.generation_seed,
                    track_window: request.repeat_windows.track,
                },
                preview::FixedGapScoringContext {
                    tracks: bridge_tracks,
                    learned_matrix: &learned_matrix,
                    config: &bridge_config,
                    reference: &reference,
                },
                move |event| {
                    if let Ok(mut snapshot) = progress_writer.lock() {
                        *snapshot = FixedGapProgressSnapshot {
                            phase: event.phase,
                            gap: event.gap,
                            total_gaps: event.total_gaps,
                            completed_gaps: event.completed_gaps,
                            evaluated_states: event.evaluated_states,
                            retained_states: event.retained_states,
                            addition_budget: event.addition_budget,
                            maximum_addition_budget: event.maximum_addition_budget,
                            path_progress: event.path_progress,
                        };
                    }
                },
            );
            drop(heartbeat);
            let mut selection = selection.map_err(|error| {
                CommandFailure::new("REPEAT_WINDOW_REPAIR_NOT_FOUND", error.to_string())
            })?;
            if selection.added_track_count == 0 {
                return Err(CommandFailure::new(
                    "REPEAT_WINDOW_REPAIR_NOT_NEEDED",
                    "the source route already satisfies the configured repeat windows",
                ));
            }
            let spacing_additions = selection.added_track_count;
            let mut smoothing_decisions = Vec::new();
            if request.extension.mode == "automatic_improvement"
                && request.extension.smooth_transitions == Some(true)
                && spacing_additions < max_added_tracks
            {
                let spacing_route = selection.final_route.clone();
                let mut smoothing_gaps = Vec::new();
                let mut smoothing_contributions = HashMap::new();
                let used_tracks = spacing_route.iter().copied().collect::<HashSet<_>>();
                let available = eligible_candidates
                    .iter()
                    .copied()
                    .filter(|candidate| !used_tracks.contains(candidate))
                    .collect::<Vec<_>>();
                for position in 1..spacing_route.len() {
                    let left = spacing_route[position - 1];
                    let right = spacing_route[position];
                    let anchor_identity = |index: usize| {
                        selected_library_route
                            .iter()
                            .position(|source| *source == index)
                            .map(|source_position| {
                                source_semantic_identities[selected_local_route[source_position]]
                                    .clone()
                            })
                            .unwrap_or_else(|| {
                                inserted_anchor_semantic_identity(
                                    index,
                                    &library,
                                    &candidate_identities,
                                )
                            })
                    };
                    let gap = bridge::evaluate_gap(
                        &spacing_route,
                        position,
                        bridge_tracks,
                        &learned_matrix,
                        &bridge_config,
                        &reference,
                    )
                    .map_err(|error| {
                        CommandFailure::new("BRIDGE_SCORING_FAILED", error.to_string())
                    })?;
                    let base_limit = available.len().min(shortlist_limit);
                    let acoustic_limit = if guidance_weights.has_target_shares() {
                        base_limit.max(retained_candidate_limit.saturating_mul(10))
                    } else {
                        base_limit
                    }
                    .min(available.len());
                    let acoustic = bridge::shortlist_candidates(
                        &spacing_route,
                        position,
                        &available,
                        acoustic_limit,
                        bridge::ShortlistScoringContext {
                            tracks: bridge_tracks,
                            learned_matrix: &learned_matrix,
                            config: &bridge_config,
                            reference: &reference,
                        },
                    )
                    .map_err(|error| {
                        CommandFailure::new("BRIDGE_SHORTLIST_FAILED", error.to_string())
                    })?;
                    let mut semantics = semantic::select_gap_candidate_matches(
                        &semantic_bundle,
                        &anchor_identity(left),
                        &anchor_identity(right),
                        &all_semantic_identities,
                        &semantic_candidate_lookup,
                    );
                    semantic_assisted |= semantics.pool != semantic::SemanticPool::BlissOnly;
                    let allowed = acoustic.iter().copied().collect::<HashSet<_>>();
                    semantics
                        .candidates
                        .retain(|candidate| allowed.contains(&candidate.candidate));
                    let supported = semantics
                        .candidates
                        .iter()
                        .map(|candidate| candidate.candidate)
                        .collect::<HashSet<_>>();
                    for candidate in &acoustic {
                        if !supported.contains(candidate) {
                            semantics.candidates.push(semantic::CandidateSemantics {
                                candidate: *candidate,
                                tier: semantic::SemanticTier::BlissOnly,
                                evidence: Vec::new(),
                            });
                        }
                    }
                    let track_id = |index: usize| {
                        original_ids_by_library
                            .get(&index)
                            .cloned()
                            .unwrap_or_else(|| bridge_candidate_id(library.metadata(index).row_id))
                    };
                    let guidance = score_guidance_for_gap(
                        &mut GuidanceRuntime {
                            host: guidance_host,
                            library: &library,
                            candidate_identities: &candidate_identities,
                            weights: &guidance_weights,
                        },
                        &request.job_id,
                        &track_id(left),
                        &track_id(right),
                        &acoustic,
                    );
                    guidance_signal_count += guidance.observed as usize;
                    let target_weights = guidance_weights
                        .target_share_weights(&acoustic, &guidance.contributions_by_candidate);
                    smoothing_contributions.insert(position, guidance.contributions_by_candidate);
                    smoothing_gaps.push(preview::AutomaticGap {
                        original_position: position,
                        left,
                        right,
                        direct_distance: gap.direct_distance,
                        direct_percentile: gap.direct_percentile,
                        semantics,
                        guidance_adjustments: guidance.adjustment_by_candidate,
                        guidance_target_weights: target_weights,
                    });
                    progress.update(
                        "bridge_selection",
                        format!(
                            "Preparing transition smoothing {}/{}",
                            position,
                            spacing_route.len() - 1
                        ),
                        Some(position),
                        Some(spacing_route.len() - 1),
                    );
                }
                let smoothing = preview::select_automatic_bridges(
                    &spacing_route,
                    &smoothing_gaps,
                    &preview::AutomaticSelectionConfig {
                        max_added_tracks: max_added_tracks - spacing_additions,
                        trigger_percentile: trigger_percentile
                            .expect("smoothing requires a threshold"),
                        variation_percent: request.selection.variation_percent,
                        generation_seed: request.selection.generation_seed,
                    },
                    bridge_tracks,
                    &learned_matrix,
                    &bridge_config,
                    &reference,
                )
                .map_err(|error| CommandFailure::new("BRIDGE_PREVIEW_FAILED", error.to_string()))?;
                for decision in smoothing.decisions {
                    let track_id = |index: usize| {
                        original_ids_by_library
                            .get(&index)
                            .cloned()
                            .unwrap_or_else(|| bridge_candidate_id(library.metadata(index).row_id))
                    };
                    smoothing_decisions.push(PreviewDecisionArtifact {
                        original_position: decision.original_position,
                        route_position: decision.route_position,
                        left_track_id: track_id(decision.left),
                        right_track_id: track_id(decision.right),
                        direct_distance: decision.direct_distance,
                        direct_percentile: decision.direct_percentile,
                        triggering: decision.direct_percentile > trigger_percentile.unwrap_or(1.0),
                        semantic_pool: decision.semantic_pool,
                        reason: decision.reason,
                        selected_bridge: decision.selected.as_ref().map(|selected| {
                            bridge_candidate_artifact(
                                &selected.evaluation,
                                &selected.semantics,
                                smoothing_contributions
                                    .get(&decision.original_position)
                                    .and_then(|candidates| {
                                        candidates.get(&selected.evaluation.candidate)
                                    })
                                    .cloned()
                                    .unwrap_or_default(),
                                &library,
                            )
                        }),
                    });
                }
                selection.final_route = smoothing.final_route;
            }
            let final_route = &selection.final_route;
            selected_route_objective = route::evaluate_adaptive_sequence(
                final_route,
                bridge_tracks,
                &learned_matrix,
                bridge_config.seed_limit,
                bridge_config.learned_percent,
            )
            .map_err(|error| {
                CommandFailure::new("REPEAT_WINDOW_REPAIR_NOT_FOUND", error.to_string())
            })?
            .objective;
            let decisions = selection
                .decisions
                .iter()
                .map(|decision| ExactPreviewDecisionArtifact {
                    original_position: decision.original_position,
                    route_position: decision.route_position,
                    left_track_id: original_ids_by_library[&decision.left].clone(),
                    right_track_id: original_ids_by_library[&decision.right].clone(),
                    direct_distance: decision.direct_distance,
                    direct_percentile: decision.direct_percentile,
                    semantic_pool: decision.semantic_pool,
                    reason: decision.reason,
                    selected_bridge: decision.selected.as_ref().map(|selected| {
                        bridge_candidate_artifact(
                            &selected.evaluation,
                            &selected.semantics,
                            guidance_contributions_by_gap
                                .get(&decision.original_position)
                                .and_then(|candidates| {
                                    candidates.get(&selected.evaluation.candidate)
                                })
                                .cloned()
                                .unwrap_or_default(),
                            &library,
                        )
                    }),
                })
                .collect::<Vec<_>>();
            semantic_assisted |= decisions.iter().any(|decision| {
                decision
                    .selected_bridge
                    .as_ref()
                    .is_some_and(|bridge| !bridge.semantic_evidence.is_empty())
            });
            let original_subsequence_preserved = final_route
                .iter()
                .filter(|index| original_ids_by_library.contains_key(index))
                .eq(selected_library_route.iter());
            let unique_membership =
                final_route.iter().collect::<HashSet<_>>().len() == final_route.len();
            let no_endpoint_tracks = final_route.first() == selected_library_route.first()
                && final_route.last() == selected_library_route.last();
            let repeat_windows_satisfied = route::repeat_violations(
                final_route,
                bridge_tracks,
                &route::SearchConfig {
                    seed_limit: bridge_config.seed_limit,
                    learned_percent: bridge_config.learned_percent,
                    deterministic_seed: request.selection.generation_seed,
                    restart_count: 0,
                    artist_window: bridge_config.artist_window,
                    album_window: bridge_config.album_window,
                },
            )
            .is_empty();
            if !(original_subsequence_preserved
                && unique_membership
                && no_endpoint_tracks
                && repeat_windows_satisfied)
            {
                return Err(CommandFailure::new(
                    "REPEAT_WINDOW_REPAIR_NOT_FOUND",
                    "the completed route failed its independent repeat-window acceptance proof",
                ));
            }
            progress.update(
                "bridge_selection",
                format!(
                    "Repaired all repeat windows with {} addition(s) across {gap_count} source gaps",
                    selection.added_track_count
                ),
                Some(gap_count),
                Some(gap_count),
            );
            if request.extension.mode == "automatic_improvement" {
                SelectionPreviewArtifact::AutomaticImprovement(
                    AutomaticImprovementSelectionArtifact {
                        mode: "automatic_improvement",
                        processing_order: "spacing-then-smoothing",
                        max_added_tracks,
                        added_track_count: final_route.len() - selected_library_route.len(),
                        spacing_additions,
                        smoothing_additions: final_route.len()
                            - selected_library_route.len()
                            - spacing_additions,
                        original_subsequence_preserved,
                        unique_membership,
                        repeat_windows_satisfied,
                        minimum_spacing_selected: true,
                        addition_reasons: decisions
                            .iter()
                            .filter_map(|decision| {
                                decision.selected_bridge.as_ref().map(|bridge| {
                                    AutomaticImprovementAdditionReason {
                                        candidate_id: bridge.candidate_id.clone(),
                                        reason: "spacing",
                                    }
                                })
                            })
                            .chain(smoothing_decisions.iter().filter_map(|decision| {
                                decision.selected_bridge.as_ref().map(|bridge| {
                                    AutomaticImprovementAdditionReason {
                                        candidate_id: bridge.candidate_id.clone(),
                                        reason: "smoothing",
                                    }
                                })
                            }))
                            .collect(),
                        final_sequence: sequence_artifact(final_route),
                        decisions: decisions
                            .into_iter()
                            .filter(|decision| decision.reason == preview::DecisionReason::Selected)
                            .map(|decision| PreviewDecisionArtifact {
                                original_position: decision.original_position,
                                route_position: decision.route_position,
                                left_track_id: decision.left_track_id,
                                right_track_id: decision.right_track_id,
                                direct_distance: decision.direct_distance,
                                direct_percentile: decision.direct_percentile,
                                triggering: true,
                                semantic_pool: decision.semantic_pool,
                                reason: decision.reason,
                                selected_bridge: decision.selected_bridge,
                            })
                            .chain(smoothing_decisions)
                            .collect(),
                    },
                )
            } else {
                SelectionPreviewArtifact::RepeatWindowRepair(Box::new(
                    RepeatWindowRepairSelectionArtifact {
                        mode: "repeat_window_repair",
                        processing_order: "global-minimum-repeat-window-repair",
                        source_track_count: selected_library_route.len(),
                        source_gap_count: gap_count,
                        max_added_tracks: selection.max_added_tracks,
                        feasible: true,
                        added_track_count: selection.added_track_count,
                        no_endpoint_tracks,
                        original_subsequence_preserved,
                        unique_membership,
                        repeat_windows_satisfied,
                        minimum_total_selected: true,
                        final_sequence: sequence_artifact(final_route),
                        decisions,
                        search: ExactSearchArtifact {
                            beam_width: EXACT_COUNT_BEAM_WIDTH,
                            search_effort: None,
                            candidate_limit: retained_candidate_limit,
                            max_tracks_per_gap: selection.stats.max_tracks_per_gap,
                            evaluated_states: selection.stats.evaluated_states,
                            retained_states: selection.stats.retained_states,
                            maximum_additions_found: selection.added_track_count,
                            structural_upper_bound: max_added_tracks,
                        },
                    },
                ))
            }
        }
        "exact_count" | "destination_route" => {
            let destination_route = request.extension.mode == "destination_route";
            let destination_automatic = destination_route
                && request.extension.destination_mode.as_deref() == Some("automatic");
            let requested_added_tracks = if destination_automatic {
                0
            } else {
                requested_exact_count.expect("exact-count request has a validated count")
            };
            progress.update(
                "bridge_selection",
                format!("Searching for exactly {requested_added_tracks} additions"),
                Some(0),
                Some(requested_added_tracks),
            );
            let max_tracks_per_gap = if destination_route {
                max_added_tracks.unwrap_or(0).max(1)
            } else {
                request.extension.max_tracks_per_gap.unwrap_or(1)
            };
            let opening_enabled = request.extension.allow_opening_track.unwrap_or(false);
            let closing_enabled = request.extension.allow_closing_track.unwrap_or(false);
            let endpoint_slots = preview::ExactEndpointSlots {
                opening: opening_enabled.then(|| {
                    let local_index = selected_local_route[0];
                    preview::ExactEndpointSlot {
                        anchor: selected_library_route[0],
                        semantics: semantic::select_endpoint_candidates(
                            &semantic_bundle,
                            &source_semantic_identities[local_index],
                            semantic::SourceEndpoint::Right,
                            &source_semantic_identities,
                            &semantic_candidates,
                        ),
                    }
                }),
                closing: closing_enabled.then(|| {
                    let local_index = *selected_local_route
                        .last()
                        .expect("validated routes have at least two tracks");
                    preview::ExactEndpointSlot {
                        anchor: *selected_library_route
                            .last()
                            .expect("validated routes have at least two tracks"),
                        semantics: semantic::select_endpoint_candidates(
                            &semantic_bundle,
                            &source_semantic_identities[local_index],
                            semantic::SourceEndpoint::Left,
                            &source_semantic_identities,
                            &semantic_candidates,
                        ),
                    }
                }),
            };
            semantic_assisted |= endpoint_slots
                .opening
                .iter()
                .chain(endpoint_slots.closing.iter())
                .any(|endpoint| endpoint.semantics.pool != semantic::SemanticPool::BlissOnly);
            let select_count = |count: usize, scoring_config: &bridge::BridgeConfig| {
                preview::select_exact_count_bridges_with_endpoints(
                    &selected_library_route,
                    &preview_gaps,
                    &preview::ExactSelectionConfig {
                        requested_added_tracks: count,
                        candidate_limit: retained_candidate_limit,
                        beam_width: EXACT_COUNT_BEAM_WIDTH,
                        max_tracks_per_gap,
                        variation_percent: request.selection.variation_percent,
                        generation_seed: request.selection.generation_seed,
                    },
                    &endpoint_slots,
                    preview::ExactScoringContext {
                        tracks: bridge_tracks,
                        learned_matrix: &learned_matrix,
                        config: scoring_config,
                        reference: &reference,
                    },
                )
                .map_err(|error| CommandFailure::new("BRIDGE_PREVIEW_FAILED", error.to_string()))
            };
            let evaluate_destination = |route: &[usize]| {
                let edges = destination_boundary_edges(
                    route,
                    destination_start_anchor.expect("destination route has a start anchor"),
                    destination_first_anchor
                        .expect("destination route has a first destination anchor"),
                    destination_last_anchor
                        .expect("destination route has a last destination anchor"),
                    destination_rejoin_anchor,
                )?;
                distance_index
                    .as_ref()
                    .expect("destination routes build a fixed distance index")
                    .evaluate_edges(edges, &adjacent_reference_candidates)
            };
            let direct_caution = request
                .extension
                .direct_transition_caution
                .as_deref()
                .unwrap_or("normal");
            let evaluate_consensus = |route: &[usize]| {
                let governing = evaluate_destination(route)?;
                let mut percentiles = vec![governing.worst_percentile];
                if direct_caution == "cautious" {
                    let selected_hash = &destination_distance_selection
                        .as_ref()
                        .expect("destination routes have model-selection evidence")
                        .1;
                    let static_hash = &static_destination_matrix
                        .as_ref()
                        .expect("destination routes always construct the Static matrix")
                        .1;
                    if static_hash != selected_hash {
                        let edges = destination_boundary_edges(
                            route,
                            destination_start_anchor.expect("destination route has a start anchor"),
                            destination_first_anchor
                                .expect("destination route has a first destination anchor"),
                            destination_last_anchor
                                .expect("destination route has a last destination anchor"),
                            destination_rejoin_anchor,
                        )?;
                        percentiles.push(
                            static_distance_index
                                .as_ref()
                                .expect("destination routes always construct the Static index")
                                .evaluate_edges(
                                    edges.iter().copied(),
                                    &adjacent_reference_candidates,
                                )?
                                .worst_percentile,
                        );
                    }
                    if scoring_matrix_sha256 != *selected_hash
                        && scoring_matrix_sha256 != *static_hash
                    {
                        if let Some(index) = learned_distance_index.as_ref() {
                            let edges = destination_boundary_edges(
                                route,
                                destination_start_anchor
                                    .expect("destination route has a start anchor"),
                                destination_first_anchor
                                    .expect("destination route has a first destination anchor"),
                                destination_last_anchor
                                    .expect("destination route has a last destination anchor"),
                                destination_rejoin_anchor,
                            )?;
                            percentiles.push(
                                index
                                    .evaluate_edges(edges, &adjacent_reference_candidates)?
                                    .worst_percentile,
                            );
                        }
                    }
                }
                Ok::<DestinationConsensusQuality, CommandFailure>(DestinationConsensusQuality {
                    governing,
                    worst_percentile: percentiles.iter().copied().fold(0.0_f64, f64::max),
                    percentile_sum: percentiles.iter().sum(),
                })
            };
            let relaxed_config = bridge::BridgeConfig {
                max_leg_percentile: f64::MAX,
                max_detour_percentile: f64::MAX,
                ..bridge_config.clone()
            };
            let destination_config = |count: usize| preview::ExactSelectionConfig {
                requested_added_tracks: count,
                candidate_limit: retained_candidate_limit,
                beam_width: destination_beam_width,
                max_tracks_per_gap: count.max(1),
                variation_percent: request.selection.variation_percent,
                generation_seed: request.selection.generation_seed,
            };
            let search_destination = |maximum: usize| {
                let distance_index = distance_index
                    .as_ref()
                    .expect("destination routes build a fixed distance index");
                let repeat = preview::DestinationRepeatContext {
                    history_route: &history_library_indices,
                    unavailable_tracks: &selected_library_route,
                    track_window: request.repeat_windows.track,
                };
                let scoring = preview::ExactScoringContext {
                    tracks: bridge_tracks,
                    learned_matrix: &learned_matrix,
                    config: &relaxed_config,
                    reference: &reference,
                };
                preview::select_destination_block_routes(
                    &selected_library_route,
                    &preview_gaps,
                    preview::DestinationBlockPlan {
                        track_count: destination_block_len,
                        rejoins_queue: destination_rejoins_queue,
                        max_added_tracks: maximum,
                    },
                    &destination_config(maximum),
                    repeat,
                    scoring,
                    |left, right| distance_index.distance(left, right),
                )
                .map_err(|error| CommandFailure::new("BRIDGE_PREVIEW_FAILED", error.to_string()))
            };
            let (
                requested_added_tracks,
                selection,
                quality_target_met,
                achieved_max_leg_percentile,
                best_effort,
                best_effort_reason,
                route_quality,
            ) = if destination_automatic {
                let threshold = trigger_percentile
                    .expect("automatic destination route has a validated threshold");
                let minimum = request.extension.min_added_tracks.unwrap_or(0);
                let maximum =
                    max_added_tracks.expect("automatic destination route has a validated maximum");
                let direct_selection = search_destination(0)?.into_iter().next();
                let direct_quality = evaluate_consensus(&selected_library_route)?;
                let cautious_consensus = direct_caution == "cautious";
                let disagreement_triggered = destination_distance_selection
                    .as_ref()
                    .expect("destination routes have direct model evidence")
                    .3
                    .disagreement_triggered_search;
                let accepted_direct = if minimum == 0
                    && direct_quality.worst_percentile <= threshold
                    && !disagreement_triggered
                {
                    direct_selection.clone()
                } else {
                    None
                };
                if let Some(direct_selection) = accepted_direct {
                    (
                        0,
                        direct_selection.selection,
                        Some(true),
                        Some(direct_quality.worst_percentile),
                        Some(false),
                        None,
                        Some(direct_quality.governing),
                    )
                } else {
                    progress.update(
                        "bridge_selection",
                        if destination_rejoins_queue {
                            format!(
                                "Searching destination-block and rejoin paths with {minimum} through {maximum} total intermediate tracks"
                            )
                        } else {
                            format!(
                                "Searching adjacent destination paths with {minimum} through {maximum} intermediate tracks"
                            )
                        },
                        Some(0),
                        Some(maximum),
                    );
                    let options = search_destination(maximum)?;
                    let aggregate_stats = aggregate_destination_option_stats(&options, maximum);
                    let searched_direct = options
                        .iter()
                        .find(|option| option.added_track_count == 0)
                        .cloned()
                        .or(direct_selection);
                    let mut qualifying = None;
                    let mut fallback = if minimum == 0 {
                        searched_direct.map(|selection| (selection, direct_quality))
                    } else {
                        None
                    };
                    for option in options
                        .into_iter()
                        .filter(|option| option.added_track_count >= minimum.max(1))
                    {
                        progress.update(
                            "bridge_selection",
                            if destination_rejoins_queue {
                                format!(
                                    "Comparing complete destination-block and rejoin route with {}/{} total intermediate tracks",
                                    option.added_track_count, maximum
                                )
                            } else {
                                format!(
                                    "Comparing adjacent destination path with {}/{} intermediate tracks",
                                    option.added_track_count, maximum
                                )
                            },
                            Some(option.added_track_count),
                            Some(maximum),
                        );
                        let quality = evaluate_consensus(
                            option
                                .selection
                                .final_route
                                .as_deref()
                                .expect("destination route options are feasible"),
                        )?;
                        let met = quality.worst_percentile <= threshold;
                        let replace_fallback = fallback.as_ref().is_none_or(
                            |(best_option, best_quality): &(
                                preview::DestinationRouteOption,
                                DestinationConsensusQuality,
                            )| {
                                destination_best_effort_candidate_is_better(
                                    cautious_consensus,
                                    option.added_track_count,
                                    &quality,
                                    best_option.added_track_count,
                                    best_quality,
                                )
                            },
                        );
                        if replace_fallback {
                            fallback = Some((option.clone(), quality.clone()));
                        }
                        if met {
                            qualifying = Some((option, quality));
                            break;
                        }
                    }
                    let (option, quality) = qualifying.or(fallback).ok_or_else(|| {
                        CommandFailure::new(
                            "DESTINATION_ROUTE_NOT_FOUND",
                            "no repeat-safe destination route could be constructed within the configured budget",
                        )
                    })?;
                    let met = quality.worst_percentile <= threshold;
                    let best_effort_reason = destination_route_outcome_reason(
                        cautious_consensus,
                        option.added_track_count,
                        maximum,
                        met,
                    );
                    let mut selection = option.selection;
                    selection.stats = aggregate_stats;
                    (
                        option.added_track_count,
                        selection,
                        Some(met),
                        Some(quality.worst_percentile),
                        Some(!met),
                        best_effort_reason,
                        Some(quality.governing),
                    )
                }
            } else if destination_route {
                let options = search_destination(requested_added_tracks)?;
                if let Some(option) = options
                    .iter()
                    .find(|option| option.added_track_count == requested_added_tracks)
                    .cloned()
                {
                    let quality = evaluate_destination(
                        option
                            .selection
                            .final_route
                            .as_deref()
                            .expect("destination route options are feasible"),
                    )?;
                    (
                        requested_added_tracks,
                        option.selection,
                        None,
                        None,
                        None,
                        None,
                        Some(quality),
                    )
                } else {
                    (
                        requested_added_tracks,
                        preview::ExactSelection {
                            requested_added_tracks,
                            final_route: None,
                            decisions: Vec::new(),
                            endpoint_decisions: Vec::new(),
                            stats: aggregate_destination_option_stats(
                                &options,
                                requested_added_tracks,
                            ),
                        },
                        None,
                        None,
                        None,
                        None,
                        None,
                    )
                }
            } else {
                (
                    requested_added_tracks,
                    select_count(requested_added_tracks, &bridge_config)?,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            };
            let feasible = selection.final_route.is_some();
            let track_id = |index: usize| {
                original_ids_by_library
                    .get(&index)
                    .cloned()
                    .unwrap_or_else(|| bridge_candidate_id(library.metadata(index).row_id))
            };
            let route_quality = route_quality
                .map(
                    |quality| -> Result<DestinationRouteQualityArtifact, CommandFailure> {
                        let (selected_role, selected_hash, _, model_selection) =
                            destination_distance_selection
                                .as_ref()
                                .expect("destination quality has model-selection evidence");
                        let final_route = selection.final_route.as_deref().ok_or_else(|| {
                            CommandFailure::new(
                        "DESTINATION_ROUTE_QUALITY_UNAVAILABLE",
                        "the selected destination route is absent from its quality artifact",
                    )
                        })?;
                        let destination_edges = destination_boundary_edges(
                            final_route,
                            destination_start_anchor.expect("destination route has a start anchor"),
                            destination_first_anchor
                                .expect("destination route has a first destination anchor"),
                            destination_last_anchor
                                .expect("destination route has a last destination anchor"),
                            destination_rejoin_anchor,
                        )?;
                        let mut secondary_models = Vec::new();
                        let mut push_secondary =
                            |role: DestinationMatrixRole,
                             hash: String,
                             quality: AdjacentRouteQuality| {
                                secondary_models.push(DestinationSecondaryModelArtifact {
                                    matrix_role: role.as_str(),
                                    matrix_sha256: hash,
                                    adjacent_legs: quality
                                        .legs
                                        .into_iter()
                                        .enumerate()
                                        .map(|(position, (left, right, distance, percentile))| {
                                            AdjacentTransitionArtifact {
                                                position: position + 1,
                                                left_track_id: track_id(left),
                                                right_track_id: track_id(right),
                                                distance,
                                                source_relative_percentile: percentile,
                                            }
                                        })
                                        .collect(),
                                    adjacent_transition_sum: quality.transition_sum,
                                    adjacent_worst_transition: quality.worst_transition,
                                    adjacent_worst_percentile: quality.worst_percentile,
                                });
                            };
                        let static_hash = static_destination_matrix
                            .as_ref()
                            .expect("destination routes always construct the Static matrix")
                            .1
                            .clone();
                        if static_hash != *selected_hash {
                            let static_quality = static_distance_index
                                .as_ref()
                                .expect(
                                    "destination routes always construct the Static distance index",
                                )
                                .evaluate_edges(
                                    destination_edges.iter().copied(),
                                    &adjacent_reference_candidates,
                                )?;
                            push_secondary(
                                DestinationMatrixRole::Static,
                                static_hash.clone(),
                                static_quality,
                            );
                        }
                        if scoring_matrix_sha256 != *selected_hash
                            && scoring_matrix_sha256 != static_hash
                        {
                            if let Some(index) = learned_distance_index.as_ref() {
                                let learned_quality = index.evaluate_edges(
                                    destination_edges.iter().copied(),
                                    &adjacent_reference_candidates,
                                )?;
                                push_secondary(
                                    DestinationMatrixRole::Learned,
                                    scoring_matrix_sha256.clone(),
                                    learned_quality,
                                );
                            }
                        }
                        Ok(DestinationRouteQualityArtifact {
                            primary_metric: "fixed-matrix-adjacent-distance",
                            reference_model: "source-relative-local-library-percentile",
                            matrix_role: selected_role.as_str(),
                            matrix_sha256: selected_hash.clone(),
                            model_selection: model_selection.clone(),
                            secondary_models,
                            adjacent_legs: quality
                                .legs
                                .into_iter()
                                .enumerate()
                                .map(|(position, (left, right, distance, percentile))| {
                                    AdjacentTransitionArtifact {
                                        position: position + 1,
                                        left_track_id: track_id(left),
                                        right_track_id: track_id(right),
                                        distance,
                                        source_relative_percentile: percentile,
                                    }
                                })
                                .collect(),
                            adjacent_transition_sum: quality.transition_sum,
                            adjacent_worst_transition: quality.worst_transition,
                            adjacent_worst_percentile: quality.worst_percentile,
                        })
                    },
                )
                .transpose()?;
            let decisions = selection
                .decisions
                .iter()
                .map(|decision| ExactPreviewDecisionArtifact {
                    original_position: decision.original_position,
                    route_position: decision.route_position,
                    left_track_id: original_ids_by_library[&decision.left].clone(),
                    right_track_id: original_ids_by_library[&decision.right].clone(),
                    direct_distance: decision.direct_distance,
                    direct_percentile: decision.direct_percentile,
                    semantic_pool: decision.semantic_pool,
                    reason: decision.reason,
                    selected_bridge: decision.selected.as_ref().map(|selected| {
                        bridge_candidate_artifact(
                            &selected.evaluation,
                            &selected.semantics,
                            guidance_contributions_by_gap
                                .get(&decision.original_position)
                                .and_then(|candidates| {
                                    candidates.get(&selected.evaluation.candidate)
                                })
                                .cloned()
                                .unwrap_or_default(),
                            &library,
                        )
                    }),
                })
                .collect::<Vec<_>>();
            let endpoint_decisions = selection
                .endpoint_decisions
                .iter()
                .map(|decision| EndpointDecisionArtifact {
                    slot: match decision.slot {
                        bridge::EndpointSlot::Opening => "opening",
                        bridge::EndpointSlot::Closing => "closing",
                    },
                    anchor_track_id: original_ids_by_library[&decision.anchor].clone(),
                    semantic_pool: decision.semantic_pool,
                    reason: decision.reason,
                    selected_track: decision
                        .selected
                        .as_ref()
                        .map(|selected| endpoint_candidate_artifact(selected, &library)),
                })
                .collect::<Vec<_>>();
            let final_sequence = selection.final_route.as_deref().map(&sequence_artifact);
            let added_track_count = selection
                .final_route
                .as_ref()
                .map_or(0, |route| route.len() - selected_library_route.len());
            let original_subsequence_preserved = selection.final_route.as_ref().map(|route| {
                route
                    .iter()
                    .filter(|index| original_ids_by_library.contains_key(index))
                    .eq(selected_library_route.iter())
            });
            let unique_membership = selection
                .final_route
                .as_ref()
                .map(|route| route.iter().collect::<HashSet<_>>().len() == route.len());
            let infeasibility = (!feasible).then_some(ExactInfeasibilityArtifact {
                code: if requested_added_tracks > selection.stats.structural_upper_bound {
                    "EXACT_COUNT_INFEASIBLE"
                } else {
                    "EXACT_COUNT_NOT_FOUND_WITHIN_SEARCH_BOUNDS"
                },
                requested_added_tracks,
                maximum_additions_found: selection.stats.maximum_additions_found,
                structural_upper_bound: selection.stats.structural_upper_bound,
            });
            SelectionPreviewArtifact::Exact(Box::new(ExactSelectionArtifact {
                mode: "exact_count",
                processing_order: if destination_route {
                    if destination_rejoins_queue {
                        "fixed-adjacent-layered-destination-block-and-rejoin-beam-search"
                    } else {
                        "fixed-adjacent-layered-destination-block-beam-search"
                    }
                } else if endpoint_slots.opening.is_some() || endpoint_slots.closing.is_some() {
                    "bounded-endpoints-and-original-gaps-beam-search"
                } else {
                    "left-to-right-original-gaps-beam-search"
                },
                requested_added_tracks,
                feasible,
                added_track_count,
                original_subsequence_preserved,
                unique_membership,
                final_sequence,
                decisions,
                endpoint_policy: (request.extension.allow_opening_track.is_some()
                    || request.extension.allow_closing_track.is_some())
                .then_some(EndpointPolicyArtifact {
                    opening_enabled,
                    closing_enabled,
                    maximum_opening_tracks: usize::from(opening_enabled),
                    maximum_closing_tracks: usize::from(closing_enabled),
                }),
                endpoint_decisions,
                quality_target_met,
                achieved_max_leg_percentile,
                best_effort,
                best_effort_reason,
                route_quality,
                history_track_ids: if destination_route {
                    request
                        .history_tracks
                        .iter()
                        .map(|track| track.id.clone())
                        .collect()
                } else {
                    Vec::new()
                },
                search: ExactSearchArtifact {
                    beam_width: destination_beam_width,
                    search_effort: destination_effort.map(|effort| effort.name),
                    candidate_limit: retained_candidate_limit,
                    max_tracks_per_gap: selection.stats.max_tracks_per_gap,
                    evaluated_states: selection.stats.evaluated_states,
                    retained_states: selection.stats.retained_states,
                    maximum_additions_found: selection.stats.maximum_additions_found,
                    structural_upper_bound: selection.stats.structural_upper_bound,
                },
                infeasibility,
            }))
        }
        "fixed_source_extension" => {
            let configured_target_count =
                request.extension.target_track_count.ok_or_else(|| {
                    CommandFailure::new(
                        "FIXED_SOURCE_EXTENSION_TARGET_REQUIRED",
                        "fixed_source_extension extension requires extension.target_track_count",
                    )
                })?;
            let duration_target = request.extension.duration_target.as_ref();
            if let Some(target) = duration_target {
                if target.minimum_ms > target.maximum_ms || target.source_ms > target.maximum_ms {
                    return Err(CommandFailure::new(
                        "DURATION_TARGET_INVALID",
                        "the source duration or target interval is invalid",
                    ));
                }
                if request.artifacts.candidate_identities.is_none() {
                    return Err(CommandFailure::new(
                        "DURATION_CANDIDATES_REQUIRED",
                        "duration extension requires a local candidate identity inventory",
                    ));
                }
            }
            let source_count = source_library_indices.len();
            let source_already_satisfies = duration_target.is_some_and(|target| {
                target.source_ms >= target.minimum_ms && target.source_ms <= target.maximum_ms
            });
            let target_track_count = if duration_target.is_some() {
                source_count + usize::from(!source_already_satisfies)
            } else {
                configured_target_count
            };
            let duration_candidates = candidate_identities
                .iter()
                .filter_map(|(index, identity)| {
                    identity
                        .duration_ms
                        .filter(|duration| *duration > 0)
                        .map(|duration| (*index, duration))
                })
                .collect::<HashMap<_, _>>();
            if duration_target.is_some()
                && !source_already_satisfies
                && !eligible_candidates
                    .iter()
                    .any(|candidate| duration_candidates.contains_key(candidate))
            {
                return Err(CommandFailure::new("DURATION_CANDIDATES_MISSING",
                    "none of the eligible candidates has a valid Lyrion track duration; update the library and retry"));
            }
            let duration_goal = duration_target.map(|target| DurationGoal {
                minimum_added_ms: target.minimum_ms.saturating_sub(target.source_ms),
                maximum_added_ms: target.maximum_ms - target.source_ms,
                candidate_durations: &duration_candidates,
            });
            progress.update(
                "bridge_selection",
                if duration_target.is_some() {
                    format!("Selecting additions within the requested duration range from {} source tracks", source_count)
                } else {
                    format!("Selecting additions to reach {target_track_count} total tracks from {} sources", source_count)
                },
                if duration_target.is_some() { None } else { Some(source_count) },
                if duration_target.is_some() { None } else { Some(target_track_count) },
            );
            let extension_result = select_fixed_source_extension(
                target_track_count,
                if duration_target.is_some() {
                    Some(if source_already_satisfies {
                        source_count
                    } else {
                        500
                    })
                } else {
                    request
                        .extension
                        .max_added_tracks
                        .map(|maximum| source_count + maximum)
                },
                &source_library_indices,
                &selected_library_route,
                &eligible_candidates,
                request.route.ordering_policy == "preserve_order",
                FixedSourceExtensionContext {
                    tracks: bridge_tracks,
                    learned_matrix: &learned_matrix,
                    route_config: &route_config,
                    selection: request.selection,
                    shortlist_limit,
                    duration_goal,
                    guidance: Some(FixedSourceGuidance {
                        host: guidance_host,
                        job_id: &request.job_id,
                        source_anchor_ids: request
                            .source_tracks
                            .iter()
                            .map(|track| track.id.clone())
                            .collect(),
                        library: &library,
                        candidate_identities: &candidate_identities,
                        weights: &guidance_weights,
                    }),
                    progress,
                },
            )?;
            selected_strategy = extension_result.selected_strategy;
            selected_route_objective = extension_result.route_metrics.objective;
            let target_track_count = if duration_target.is_some() {
                extension_result.final_route.len()
            } else {
                target_track_count
            };
            let requested_added_tracks = target_track_count - source_library_indices.len();
            let duration_result = duration_target
                .map(|target| {
                    checked_duration_result(
                        target,
                        &extension_result
                            .additions
                            .iter()
                            .map(|addition| addition.candidate)
                            .collect::<Vec<_>>(),
                        &duration_candidates,
                    )
                })
                .transpose()?;
            let original_subsequence_preserved = extension_result
                .final_route
                .iter()
                .filter(|index| original_ids_by_library.contains_key(index))
                .eq(selected_library_route.iter());
            let unique_membership = extension_result
                .final_route
                .iter()
                .collect::<HashSet<_>>()
                .len()
                == extension_result.final_route.len();
            let all_source_tracks_retained_once = source_library_indices.iter().all(|source| {
                extension_result
                    .final_route
                    .iter()
                    .filter(|index| *index == source)
                    .count()
                    == 1
            });
            let eligible_candidate_set =
                eligible_candidates.iter().copied().collect::<HashSet<_>>();
            let all_additions_from_local_inventory = extension_result
                .additions
                .iter()
                .all(|addition| eligible_candidate_set.contains(&addition.candidate));
            semantic_assisted |= extension_result
                .additions
                .iter()
                .any(|addition| !addition.semantics.evidence.is_empty());
            let repeat_violations = route::repeat_violations(
                &extension_result.final_route,
                bridge_tracks,
                &route_config,
            );
            let artist_repeat_window_satisfied = repeat_violations
                .iter()
                .all(|violation| violation.kind != "artist");
            let album_repeat_window_satisfied = repeat_violations
                .iter()
                .all(|violation| violation.kind != "album");
            let relevance_minimum = extension_result
                .additions
                .iter()
                .map(|addition| addition.relevance_distance)
                .min_by(f64::total_cmp)
                .unwrap_or(0.0);
            let relevance_maximum = extension_result
                .additions
                .iter()
                .map(|addition| addition.relevance_distance)
                .max_by(f64::total_cmp)
                .unwrap_or(0.0);
            let relevance_mean = extension_result
                .additions
                .iter()
                .map(|addition| addition.relevance_distance)
                .sum::<f64>()
                / extension_result.additions.len().max(1) as f64;
            SelectionPreviewArtifact::FixedSourceExtension(FixedSourceExtensionSelectionArtifact {
                mode: "fixed_source_extension",
                processing_order: "full-source-relevance-then-complete-membership-route",
                target_track_count,
                requested_added_tracks,
                feasible: true,
                added_track_count: extension_result.additions.len(),
                duration_result,
                original_subsequence_preserved,
                unique_membership,
                relevance_reference_track_count: source_library_indices.len(),
                relevance_summary: FixedSourceExtensionRelevanceSummaryArtifact {
                    minimum_distance: relevance_minimum,
                    mean_distance: relevance_mean,
                    maximum_distance: relevance_maximum,
                },
                route_summary: FixedSourceExtensionRouteSummaryArtifact {
                    strategy: extension_result.selected_strategy,
                    transition_sum: extension_result.route_metrics.transition_sum,
                    worst_transition: extension_result.route_metrics.worst_transition,
                    objective: extension_result.route_metrics.objective,
                    arc_error: extension_result.route_metrics.arc_error,
                },
                guidance_candidate_pool: extension_result.guidance_candidate_pool,
                acceptance_proofs: FixedSourceExtensionAcceptanceProofsArtifact {
                    exact_target_satisfied: extension_result.final_route.len()
                        == target_track_count,
                    all_source_tracks_retained_once,
                    all_additions_from_local_inventory,
                    unique_membership,
                    artist_repeat_window_satisfied,
                    album_repeat_window_satisfied,
                    track_repeat_window_satisfied_by_unique_membership: unique_membership,
                },
                final_sequence: sequence_artifact(&extension_result.final_route),
                selected_additions: extension_result
                    .additions
                    .into_iter()
                    .map(|addition| FixedSourceExtensionAdditionArtifact {
                        candidate_id: bridge_candidate_id(
                            library.metadata(addition.candidate).row_id,
                        ),
                        relevance_distance: addition.relevance_distance,
                        semantic_pool: if addition.semantics.evidence.is_empty() {
                            semantic::SemanticPool::BlissOnly
                        } else if addition.semantics.evidence.iter().any(|evidence| {
                            evidence.scope == semantic::EvidenceScope::EndpointLocal
                        }) {
                            semantic::SemanticPool::EndpointLocal
                        } else {
                            semantic::SemanticPool::CollectionFallback
                        },
                        semantic_tier: addition.semantics.tier,
                        semantic_evidence: addition.semantics.evidence,
                        guidance_contributions: addition.guidance_contributions,
                    })
                    .collect(),
            })
        }
        _ => unreachable!("bridge mode is checked before analysis"),
    };
    timings.record("bridge_selection", started.elapsed());
    progress.update(
        "bridge_selection",
        "Bridge/addition selection completed",
        None,
        None,
    );

    let gap_context_mode = if matches!(
        request.extension.mode.as_str(),
        "automatic" | "automatic_improvement" | "exact_count"
    ) && request.scoring.algorithm == "adaptive"
    {
        Some(match request.extension.gap_context_mode.as_deref() {
            Some("frozen") => "frozen",
            Some("rolling") | None => "rolling",
            Some(_) => unreachable!("gap context mode was validated"),
        })
    } else {
        None
    };
    let (context_policy, seed_policy) = match request.extension.mode.as_str() {
        "destination_route" => (
            "frozen-destination-route-context",
            "recent immutable listening history plus the locked route start",
        ),
        "fixed_source_extension" => (
            "fixed-source-relevance-then-rolling-route-context",
            "complete immutable source set for relevance; preceding selected tracks for routing",
        ),
        "automatic" | "automatic_improvement" | "exact_count"
            if gap_context_mode == Some("frozen") =>
        {
            (
                "frozen-per-source-gap-context",
                "preceding route context ending at each original gap's left anchor",
            )
        }
        "automatic" | "automatic_improvement" | "exact_count" => (
            "rolling-evolving-gap-context",
            "up-to-seed-limit preceding tracks, including additions already placed",
        ),
        _ => (
            "rolling-recent-track-context",
            "up-to-seed-limit preceding tracks",
        ),
    };
    let scoring_provenance = build_scoring_provenance(
        &request,
        &validation,
        ScoringProvenanceInput {
            context_policy,
            seed_policy,
            effective_base_learned_percent: learned_percent,
            base_matrix_sha256: &scoring_matrix_sha256,
            gap_context_mode,
        },
    );

    Ok(BridgeAnalysisArtifact {
        schema_version: 1,
        artifact_kind: "contextual-bridge-analysis-v1",
        program: PROGRAM,
        version: VERSION,
        core_api: "0.1",
        job_id: request.job_id,
        request_sha256: validation.request_sha256,
        database_sha256: validation.database_sha256,
        learned_matrix_sha256: scoring_matrix_sha256,
        local_candidate_inventory_sha256: validation.local_candidate_inventory_sha256,
        semantic_evidence_sha256: validation.semantic_evidence_sha256,
        algorithm_requested: request.scoring.algorithm,
        ordering_policy: request.route.ordering_policy,
        learned_percent,
        seed_limit,
        deterministic_seed,
        restart_count,
        parallel_execution,
        selected_strategy,
        source_track_ids: request
            .source_tracks
            .iter()
            .map(|track| track.id.clone())
            .collect(),
        selected_track_ids,
        selected_route_objective,
        usable_library_track_count: library.len(),
        local_candidate_track_count: validation.local_candidate_track_count,
        non_local_candidate_excluded_count: validation
            .local_candidate_track_count
            .map(|count| library.len().saturating_sub(count)),
        eligible_candidate_count: eligible_candidates.len(),
        genre_filter: candidate_genre_filter
            .artifact(genre_excluded_count, christmas_excluded_count),
        frozen_reference_count: reference.len(),
        trigger_percentile,
        max_leg_percentile: if request.extension.mode == "destination_route" {
            trigger_percentile.unwrap_or(bridge::DEFAULT_MAX_LEG_PERCENTILE)
        } else {
            bridge::DEFAULT_MAX_LEG_PERCENTILE
        },
        max_detour_percentile: bridge::DEFAULT_MAX_DETOUR_PERCENTILE,
        retained_candidate_limit,
        semantic_mode: if semantic_assisted {
            "semantic-assisted".to_owned()
        } else if semantic_bundle.edges.is_empty() && semantic_bundle.providers.is_empty() {
            "bliss-only-empty-graph".to_owned()
        } else {
            "bliss-only-no-usable-edges".to_owned()
        },
        provider_states: semantic_bundle.providers,
        guidance_addon_diagnostics: guidance_host.diagnostics.clone(),
        guidance_reader_lifecycle: Vec::new(),
        guidance_signal_count: guidance_host
            .accepted_signal_count()
            .max(guidance_signal_count),
        gaps,
        selection_preview,
        scoring_provenance,
        performance: None,
    })
}

#[cfg(test)]
fn analyze_bridge_request(path: &Path) -> Result<BridgeAnalysisArtifact, CommandFailure> {
    analyze_bridge_request_with_options(path, &RuntimeOptions::disabled())
}

fn analyze_bridge_request_with_options(
    path: &Path,
    options: &RuntimeOptions,
) -> Result<BridgeAnalysisArtifact, CommandFailure> {
    let overall_started = Instant::now();
    let mut progress = ProgressReporter::new(options.progress_path.clone());
    progress.update("starting", "Starting bridge/addition analysis", None, None);
    let mut timings = StageTimings::default();
    let validated = prepare_runtime_request(path, options, &mut timings, &mut progress)?;
    let ValidatedRequest {
        summary: validation,
        request,
        learned_matrix,
        semantic_bundle,
        library,
        local_candidate_rows,
        candidate_identities,
        database_cache,
        mut guidance_host,
    } = validated;
    if !matches!(request.scoring.algorithm.as_str(), "adaptive" | "static") {
        return Err(CommandFailure::new(
            "SCORING_ALGORITHM_UNSUPPORTED",
            format!(
                "the bridge command currently supports adaptive/static scoring, not '{}'",
                request.scoring.algorithm
            ),
        ));
    }
    if !matches!(
        request.route.ordering_policy.as_str(),
        "optimize_order" | "preserve_order" | "queue_destination"
    ) {
        return Err(CommandFailure::new(
            "ROUTE_POLICY_UNSUPPORTED",
            format!(
                "the bridge command currently supports optimize_order, preserve_order, or queue_destination, not '{}'",
                request.route.ordering_policy
            ),
        ));
    }
    if request.route.objective != "bottleneck_then_sum" {
        return Err(CommandFailure::new(
            "ROUTE_OBJECTIVE_UNSUPPORTED",
            format!(
                "the bridge command currently supports bottleneck_then_sum, not '{}'",
                request.route.objective
            ),
        ));
    }
    if request.extension.mode == "destination_route" {
        let destination_mode = request
            .extension
            .destination_mode
            .as_deref()
            .ok_or_else(|| {
                CommandFailure::new(
                    "DESTINATION_ROUTE_MODE_REQUIRED",
                    "destination_route requires extension.destination_mode=automatic or exact",
                )
            })?;
        if !matches!(destination_mode, "automatic" | "exact") {
            return Err(CommandFailure::new(
                "DESTINATION_ROUTE_MODE_INVALID",
                "destination_route requires extension.destination_mode=automatic or exact",
            ));
        }
        let caution = request
            .extension
            .direct_transition_caution
            .as_deref()
            .unwrap_or("normal");
        if !matches!(caution, "normal" | "cautious") {
            return Err(CommandFailure::new(
                "DESTINATION_ROUTE_CAUTION_INVALID",
                "direct_transition_caution must be normal or cautious",
            ));
        }
        if destination_mode == "exact" && request.extension.direct_transition_caution.is_some() {
            return Err(CommandFailure::new(
                "DESTINATION_ROUTE_CAUTION_UNSUPPORTED",
                "direct_transition_caution applies only to automatic destination routing",
            ));
        }
        if request.route.ordering_policy != "queue_destination" {
            return Err(CommandFailure::new(
                "DESTINATION_ROUTE_POLICY_REQUIRED",
                "destination_route requires route.ordering_policy=queue_destination",
            ));
        }
        let start = request.route.start_track_id.as_deref().ok_or_else(|| {
            CommandFailure::new(
                "DESTINATION_ROUTE_START_REQUIRED",
                "destination_route requires route.start_track_id",
            )
        })?;
        let destination = request
            .route
            .destination_track_id
            .as_deref()
            .ok_or_else(|| {
                CommandFailure::new(
                    "DESTINATION_ROUTE_TARGET_REQUIRED",
                    "destination_route requires route.destination_track_id",
                )
            })?;
        let destination_block = destination_block_ids(&request.route);
        if destination_block.first().copied() != Some(destination) {
            return Err(CommandFailure::new(
                "DESTINATION_ROUTE_BLOCK_INVALID",
                "route.destination_track_ids must begin with route.destination_track_id",
            ));
        }
        let rejoin = request.route.rejoin_track_id.as_deref();
        let start_position = request
            .source_tracks
            .iter()
            .position(|track| track.id == start)
            .ok_or_else(|| {
                CommandFailure::new(
                    "DESTINATION_ROUTE_START_INVALID",
                    "route.start_track_id is not present in source_tracks",
                )
            })?;
        let mut destination_positions = Vec::with_capacity(destination_block.len());
        for destination_id in &destination_block {
            let destination_position = request
                .source_tracks
                .iter()
                .position(|track| track.id == *destination_id)
                .ok_or_else(|| {
                    CommandFailure::new(
                        "DESTINATION_ROUTE_TARGET_INVALID",
                        format!(
                            "destination block track '{destination_id}' is not present in source_tracks"
                        ),
                    )
                })?;
            destination_positions.push(destination_position);
        }
        let destination_position = destination_positions[0];
        let destination_end_position = *destination_positions
            .last()
            .expect("destination routes have at least one destination track");
        let destination_contiguous = destination_positions
            .iter()
            .enumerate()
            .all(|(offset, position)| *position == destination_position + offset);
        let anchors_valid = if let Some(rejoin) = rejoin {
            let rejoin_position = request
                .source_tracks
                .iter()
                .position(|track| track.id == rejoin)
                .ok_or_else(|| {
                    CommandFailure::new(
                        "DESTINATION_ROUTE_REJOIN_INVALID",
                        "route.rejoin_track_id is not present in source_tracks",
                    )
                })?;
            destination_contiguous
                && start_position + 1 == destination_position
                && destination_end_position + 1 == rejoin_position
                && rejoin_position + 1 == request.source_tracks.len()
        } else {
            destination_contiguous
                && start_position + 1 == destination_position
                && destination_end_position + 1 == request.source_tracks.len()
        };
        if !anchors_valid {
            return Err(CommandFailure::new(
                "DESTINATION_ROUTE_ANCHORS_INVALID",
                if rejoin.is_some() {
                    "a rejoining destination_route requires start, the ordered destination block, and rejoin to be the final source_tracks"
                } else {
                    "destination_route requires the start and ordered destination block to be the final source_tracks"
                },
            ));
        }
        let maximum = request.extension.max_added_tracks.unwrap_or(0);
        let minimum = request.extension.min_added_tracks.unwrap_or(0);
        if maximum > preview::MAX_EXACT_TRACKS_PER_GAP {
            return Err(CommandFailure::new(
                "DESTINATION_ROUTE_MAX_UNSUPPORTED",
                format!(
                    "destination routes support at most {} intermediate tracks",
                    preview::MAX_EXACT_TRACKS_PER_GAP
                ),
            ));
        }
        if minimum > maximum {
            return Err(CommandFailure::new(
                "DESTINATION_ROUTE_MIN_INVALID",
                "minimum intermediate count exceeds the configured destination-route maximum",
            ));
        }
        if destination_mode == "exact" && request.extension.min_added_tracks.is_some() {
            return Err(CommandFailure::new(
                "DESTINATION_ROUTE_MIN_UNSUPPORTED",
                "minimum intermediate count applies only to automatic destination routing",
            ));
        }
        if request.extension.destination_mode.as_deref() == Some("exact")
            && request.extension.additional_track_count.unwrap_or(0) > maximum
        {
            return Err(CommandFailure::new(
                "DESTINATION_ROUTE_COUNT_INVALID",
                "exact intermediate count exceeds the configured destination-route maximum",
            ));
        }
    } else {
        if !request.history_tracks.is_empty() {
            return Err(CommandFailure::new(
                "LISTENING_HISTORY_UNSUPPORTED",
                "history_tracks is supported only by destination_route",
            ));
        }
        if request.route.ordering_policy == "queue_destination"
            || request.route.start_track_id.is_some()
            || request.route.destination_track_id.is_some()
            || !request.route.destination_track_ids.is_empty()
            || request.route.rejoin_track_id.is_some()
        {
            return Err(CommandFailure::new(
                "ROUTE_LOCK_UNSUPPORTED",
                "queue_destination and endpoint locks are supported only by destination_route",
            ));
        }
    }
    if request.route.search.time_budget_ms.is_some() {
        return Err(CommandFailure::new(
            "TIME_BUDGET_UNSUPPORTED",
            "time-budget termination is not deterministic and is not implemented yet",
        ));
    }
    if !matches!(
        request.extension.mode.as_str(),
        "automatic"
            | "automatic_improvement"
            | "exact_count"
            | "fixed_gap_count"
            | "repeat_window_repair"
            | "fixed_source_extension"
            | "destination_route"
    ) {
        return Err(CommandFailure::new(
            "EXTENSION_MODE_UNSUPPORTED",
            format!(
                "the bridge command currently analyzes automatic, exact_count, fixed_gap_count, repeat_window_repair, fixed_source_extension, or destination_route extension, not '{}'",
                request.extension.mode
            ),
        ));
    }
    if let Some(mode) = request.extension.gap_context_mode.as_deref() {
        if !matches!(mode, "rolling" | "frozen") {
            return Err(CommandFailure::new(
                "GAP_CONTEXT_MODE_INVALID",
                format!("unsupported extension.gap_context_mode '{mode}'"),
            ));
        }
        if !matches!(
            request.extension.mode.as_str(),
            "automatic"
                | "automatic_improvement"
                | "exact_count"
                | "fixed_gap_count"
                | "repeat_window_repair"
        ) {
            return Err(CommandFailure::new(
                "GAP_CONTEXT_MODE_UNSUPPORTED",
                "extension.gap_context_mode is supported only for automatic, exact_count, fixed_gap_count, and repeat_window_repair additions",
            ));
        }
        if request.scoring.algorithm != "adaptive" && mode == "frozen" {
            return Err(CommandFailure::new(
                "GAP_CONTEXT_MODE_REQUIRES_ADAPTIVE",
                "frozen gap context requires adaptive scoring",
            ));
        }
    }
    if request.extension.max_tracks_per_gap.is_some() && request.extension.mode != "exact_count" {
        return Err(CommandFailure::new(
            "MAX_TRACKS_PER_GAP_UNSUPPORTED",
            "extension.max_tracks_per_gap is supported only for exact_count requests",
        ));
    }
    if request.extension.tracks_per_gap.is_some() && request.extension.mode != "fixed_gap_count" {
        return Err(CommandFailure::new(
            "FIXED_GAP_COUNT_INVALID",
            "extension.tracks_per_gap is supported only for fixed_gap_count requests",
        ));
    }
    if (request.extension.allow_opening_track.is_some()
        || request.extension.allow_closing_track.is_some())
        && request.extension.mode != "exact_count"
    {
        return Err(CommandFailure::new(
            "ENDPOINT_SLOTS_UNSUPPORTED",
            "endpoint slots are supported only for exact_count requests",
        ));
    }
    if request.extension.max_tracks_per_gap.unwrap_or(1) > 1
        && request.route.ordering_policy != "preserve_order"
    {
        return Err(CommandFailure::new(
            "MULTI_TRACK_GAPS_REQUIRE_PRESERVE_ORDER",
            "more than one bridge per gap currently requires preserve_order",
        ));
    }
    let (learned_matrix, scoring_matrix_sha256, learned_percent) = effective_adaptive_matrix(
        &request,
        learned_matrix.as_ref(),
        validation.learned_matrix_sha256.as_ref(),
    )?;
    let mut artifact = analyze_bridge_validated(
        validation,
        request,
        semantic_bundle,
        learned_matrix,
        scoring_matrix_sha256,
        learned_percent,
        library.expect("runtime validation always provides a decoded library"),
        local_candidate_rows,
        candidate_identities,
        &mut guidance_host,
        &mut timings,
        &mut progress,
    )?;
    artifact.guidance_reader_lifecycle = guidance_host.finish_readers();
    artifact.performance = timings.finish(options.timings, overall_started, database_cache);
    progress.update("completed", "Optimization finished", None, None);
    Ok(artifact)
}

impl<'a> FixedMatrixDistanceIndex<'a> {
    fn new(tracks: &'a [route::RouteTrack], matrix: &Array2<f32>) -> Self {
        let transformed = tracks
            .par_iter()
            .map(|track| {
                std::array::from_fn(|row| {
                    (0..FEATURE_COUNT)
                        .map(|column| matrix[(row, column)] * track.features[column])
                        .sum::<f32>()
                })
            })
            .collect::<Vec<FeatureVector>>();
        let quadratic = tracks
            .par_iter()
            .zip(transformed.par_iter())
            .map(|(track, transformed)| {
                track
                    .features
                    .iter()
                    .zip(transformed)
                    .map(|(feature, projected)| feature * projected)
                    .sum::<f32>()
            })
            .collect();
        Self {
            tracks,
            transformed,
            quadratic,
        }
    }

    fn distance(&self, left: usize, right: usize) -> f64 {
        let left_right = self.tracks[left]
            .features
            .iter()
            .zip(&self.transformed[right])
            .map(|(feature, projected)| feature * projected)
            .sum::<f32>();
        let right_left = self.tracks[right]
            .features
            .iter()
            .zip(&self.transformed[left])
            .map(|(feature, projected)| feature * projected)
            .sum::<f32>();
        f64::from(
            (self.quadratic[left] + self.quadratic[right] - left_right - right_left)
                .max(0.0)
                .sqrt(),
        )
    }

    fn destination_prefilter(
        &self,
        left: usize,
        right: usize,
        candidates: &[usize],
        limit: usize,
    ) -> Vec<usize> {
        if limit == 0 || candidates.is_empty() {
            return Vec::new();
        }
        if candidates.len() <= limit {
            return candidates.to_vec();
        }

        #[derive(Clone, Copy)]
        struct CandidateScore {
            candidate: usize,
            left: f64,
            right: f64,
        }

        let mut scores = candidates
            .par_iter()
            .map(|candidate| CandidateScore {
                candidate: *candidate,
                left: self.distance(left, *candidate),
                right: self.distance(*candidate, right),
            })
            .collect::<Vec<_>>();
        let endpoint_quota = (limit / 4).max(1).min(scores.len());
        let mut selected = HashSet::with_capacity(limit);
        let mut result = Vec::with_capacity(limit);

        let mut left_order = (0..scores.len()).collect::<Vec<_>>();
        left_order.select_nth_unstable_by(endpoint_quota, |left_index, right_index| {
            scores[*left_index]
                .left
                .total_cmp(&scores[*right_index].left)
                .then_with(|| {
                    scores[*left_index]
                        .candidate
                        .cmp(&scores[*right_index].candidate)
                })
        });
        left_order.truncate(endpoint_quota);
        left_order.sort_unstable_by(|left_index, right_index| {
            scores[*left_index]
                .left
                .total_cmp(&scores[*right_index].left)
                .then_with(|| {
                    scores[*left_index]
                        .candidate
                        .cmp(&scores[*right_index].candidate)
                })
        });
        for index in left_order {
            let candidate = scores[index].candidate;
            if selected.insert(candidate) {
                result.push(candidate);
            }
        }

        let mut right_order = (0..scores.len()).collect::<Vec<_>>();
        right_order.select_nth_unstable_by(endpoint_quota, |left_index, right_index| {
            scores[*left_index]
                .right
                .total_cmp(&scores[*right_index].right)
                .then_with(|| {
                    scores[*left_index]
                        .candidate
                        .cmp(&scores[*right_index].candidate)
                })
        });
        right_order.truncate(endpoint_quota);
        right_order.sort_unstable_by(|left_index, right_index| {
            scores[*left_index]
                .right
                .total_cmp(&scores[*right_index].right)
                .then_with(|| {
                    scores[*left_index]
                        .candidate
                        .cmp(&scores[*right_index].candidate)
                })
        });
        for index in right_order {
            let candidate = scores[index].candidate;
            if selected.insert(candidate) {
                result.push(candidate);
            }
        }

        scores.par_sort_unstable_by(|left_score, right_score| {
            left_score
                .left
                .max(left_score.right)
                .total_cmp(&right_score.left.max(right_score.right))
                .then_with(|| {
                    (left_score.left + left_score.right)
                        .total_cmp(&(right_score.left + right_score.right))
                })
                .then_with(|| left_score.candidate.cmp(&right_score.candidate))
        });
        for score in scores {
            if result.len() == limit {
                break;
            }
            if selected.insert(score.candidate) {
                result.push(score.candidate);
            }
        }
        result
    }

    fn source_relative_percentile(
        &self,
        left: usize,
        observed_distance: f64,
        reference_candidates: &[usize],
    ) -> Result<f64, CommandFailure> {
        let population = reference_candidates
            .iter()
            .filter(|candidate| **candidate != left)
            .count();
        if population == 0 {
            return Err(CommandFailure::new(
                "DESTINATION_ROUTE_QUALITY_UNAVAILABLE",
                "an adjacent transition has no source-relative reference population",
            ));
        }
        let below = reference_candidates
            .par_iter()
            .filter(|candidate| **candidate != left)
            .filter(|candidate| self.distance(left, **candidate) < observed_distance)
            .count();
        Ok((below as f64 / population.saturating_sub(1).max(1) as f64).min(1.0))
    }

    fn evaluate_edges(
        &self,
        edges: impl IntoIterator<Item = (usize, usize)>,
        reference_candidates: &[usize],
    ) -> Result<AdjacentRouteQuality, CommandFailure> {
        if reference_candidates.len() < 2 {
            return Err(CommandFailure::new(
                "DESTINATION_ROUTE_QUALITY_UNAVAILABLE",
                "adjacent route quality requires at least two reference tracks",
            ));
        }
        let legs = edges
            .into_iter()
            .map(|(left, right)| {
                let distance = self.distance(left, right);
                let percentile =
                    self.source_relative_percentile(left, distance, reference_candidates)?;
                Ok((left, right, distance, percentile))
            })
            .collect::<Result<Vec<_>, CommandFailure>>()?;
        if legs.is_empty() {
            return Err(CommandFailure::new(
                "DESTINATION_ROUTE_QUALITY_UNAVAILABLE",
                "destination route quality requires at least one routed boundary",
            ));
        }
        Ok(AdjacentRouteQuality {
            transition_sum: legs.iter().map(|leg| leg.2).sum(),
            worst_transition: legs.iter().map(|leg| leg.2).fold(0.0_f64, f64::max),
            worst_percentile: legs.iter().map(|leg| leg.3).fold(0.0_f64, f64::max),
            legs,
        })
    }
}
fn repeat_key(value: &str) -> String {
    value.trim().to_lowercase()
}

fn route_track_ids(route: &[usize], tracks: &[SourceTrack]) -> Vec<String> {
    route
        .iter()
        .map(|index| tracks[*index].id.clone())
        .collect()
}

fn route_candidate_artifact(
    candidate: &route::CandidateRoute,
    tracks: &[SourceTrack],
) -> RouteCandidateArtifact {
    RouteCandidateArtifact {
        strategy: candidate.strategy,
        track_ids: route_track_ids(&candidate.route, tracks),
        transition_sum: candidate.metrics.transition_sum,
        worst_transition: candidate.metrics.worst_transition,
        objective: candidate.metrics.objective,
        arc_error: candidate.metrics.arc_error,
    }
}
fn print_result<T: Serialize>(result: Result<T, CommandFailure>) {
    match result {
        Ok(output) => println!(
            "{}",
            serde_json::to_string(&output).expect("command output serializes")
        ),
        Err(error) => {
            eprintln!(
                "{}",
                serde_json::to_string(&error).expect("command error serializes")
            );
            std::process::exit(1);
        }
    }
}

fn main() {
    configure_parallelism();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some((command, path, options)) = parse_request_command(&args) {
        match command {
            "validate" if !options.timings && options.cache_dir.is_none() => {
                print_result(validate_request(path));
            }
            "score" if !options.timings && options.cache_dir.is_none() => {
                print_result(score_request(path));
            }
            "route" => print_result(optimize_route_request_with_options(path, &options)),
            "bridge" => print_result(analyze_bridge_request_with_options(path, &options)),
            _ => {
                eprintln!("{}", usage());
                std::process::exit(2);
            }
        }
        return;
    }
    match args.as_slice() {
        [command] if command == "version" => println!("{PROGRAM} {VERSION}"),
        [command, format] if command == "version" && format == "--json" => {
            println!("{}", version_metadata_json());
        }
        _ => {
            eprintln!("{}", usage());
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn genres(values: &[&str]) -> HashSet<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    fn repeat_track(id: &str, artist_key: &str, album: &str) -> SourceTrack {
        SourceTrack {
            id: id.to_owned(),
            database_file: Some(format!("{id}.flac")),
            title: Some(id.to_owned()),
            artist: Some(artist_key.to_owned()),
            album: Some(album.to_owned()),
            recording_mbid: None,
            artist_mbids: Vec::new(),
            artist_identity_keys: vec![artist_key.to_owned()],
            primary_artist_identity_key: Some(artist_key.to_owned()),
        }
    }

    #[test]
    fn destination_repeat_preflight_reports_the_governing_minimum() {
        let history = vec![
            repeat_track("old-album-track", "artist:other", "destination album"),
            repeat_track("recent-track", "artist:other", "other album"),
        ];
        let prefix = vec![repeat_track("start", "artist:destination", "start album")];
        let destination = repeat_track("destination", "artist:destination", "destination album");
        let windows = RepeatWindows {
            artist: 5,
            album: 10,
            track: 100,
            artist_identity_mode: ArtistRepeatMode::SharedArtist,
        };

        let requirement = destination_repeat_requirement(&history, &prefix, &destination, &windows);

        assert_eq!(requirement.artist, 5);
        assert_eq!(requirement.album, 8);
        assert_eq!(requirement.track, 0);
        assert_eq!(requirement.minimum(), 8);
        assert_eq!(
            requirement.explanation(&windows),
            "artist window 5 requires 5; album window 10 requires 8"
        );
    }

    #[test]
    fn destination_repeat_preflight_accounts_for_exact_track_history() {
        let destination = repeat_track("destination", "artist:destination", "album");
        let history = vec![repeat_track("destination", "artist:other", "other album")];
        let prefix = vec![repeat_track("start", "artist:start", "start album")];
        let windows = RepeatWindows {
            artist: 0,
            album: 0,
            track: 100,
            artist_identity_mode: ArtistRepeatMode::SharedArtist,
        };

        let requirement = destination_repeat_requirement(&history, &prefix, &destination, &windows);

        assert_eq!(requirement.track, 99);
        assert_eq!(requirement.minimum(), 99);
    }

    #[test]
    fn destination_album_preflight_accounts_for_all_immutable_tracks() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/synthetic/automatic-bridge-request.json");
        let mut v: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        v["source_tracks"] = serde_json::json!([
            {"id":"start","artist":"A","album":"X"},
            {"id":"first","artist":"B","album":"Y"},
            {"id":"second","artist":"A","album":"X"}
        ]);
        v["history_tracks"] = serde_json::json!([]);
        v["route"]["start_track_id"] = serde_json::json!("start");
        v["route"]["destination_track_id"] = serde_json::json!("first");
        v["route"]["destination_track_ids"] = serde_json::json!(["first", "second"]);
        v["route"]["rejoin_track_id"] = Value::Null;
        v["repeat_windows"] = serde_json::json!({"artist":0,"album":5,"track":0});
        v["extension"]["mode"] = serde_json::json!("destination_route");
        v["extension"]["destination_mode"] = serde_json::json!("automatic");
        v["extension"]["max_added_tracks"] = serde_json::json!(3);
        let short: Request = serde_json::from_value(v.clone()).unwrap();
        assert_eq!(
            preflight_destination_repeat_budget(&short)
                .unwrap_err()
                .code,
            "DESTINATION_ROUTE_BUDGET_UNSATISFIABLE"
        );
        v["extension"]["max_added_tracks"] = serde_json::json!(4);
        let enough: Request = serde_json::from_value(v.clone()).unwrap();
        assert!(preflight_destination_repeat_budget(&enough).is_ok());

        v["source_tracks"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({"id":"rejoin","artist":"B","album":"Y"}));
        v["route"]["rejoin_track_id"] = serde_json::json!("rejoin");
        // Four tracks are required before the block and four after it.
        v["extension"]["max_added_tracks"] = serde_json::json!(7);
        let short_roundtrip: Request = serde_json::from_value(v.clone()).unwrap();
        assert_eq!(
            preflight_destination_repeat_budget(&short_roundtrip)
                .unwrap_err()
                .code,
            "DESTINATION_ROUTE_BUDGET_UNSATISFIABLE"
        );
        v["extension"]["max_added_tracks"] = serde_json::json!(8);
        let enough_roundtrip: Request = serde_json::from_value(v).unwrap();
        assert!(preflight_destination_repeat_budget(&enough_roundtrip).is_ok());
    }

    #[test]
    fn fixed_gap_preflight_respects_reordering_and_checks_track_repeats() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/synthetic/fixed-gap-count-request.json");
        let mut v: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        v["route"]["ordering_policy"] = serde_json::json!("preserve_order");
        v["source_tracks"][0]["database_file"] = serde_json::json!("same.flac");
        v["source_tracks"][1]["database_file"] = serde_json::json!("same.flac");
        v["repeat_windows"] = serde_json::json!({"artist":0,"album":0,"track":100});
        let preserve: Request = serde_json::from_value(v.clone()).unwrap();
        assert_eq!(
            preflight_fixed_gap_repeat_budget(&preserve)
                .unwrap_err()
                .code,
            "FIXED_GAP_SOURCE_REPEAT_CONFLICT"
        );
        v["route"]["ordering_policy"] = serde_json::json!("optimize_order");
        let optimize: Request = serde_json::from_value(v.clone()).unwrap();
        assert!(preflight_fixed_gap_repeat_budget(&optimize).is_ok());
        v["route"]["ordering_policy"] = serde_json::json!("preserve_order");
        v["source_tracks"][0]["database_file"] = serde_json::json!("");
        v["source_tracks"][1]["database_file"] = serde_json::json!("");
        let empty_files: Request = serde_json::from_value(v).unwrap();
        assert!(preflight_fixed_gap_repeat_budget(&empty_files).is_ok());
    }

    #[test]
    fn legacy_exact_count_preflight_uses_the_maximum_per_gap() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/synthetic/fixed-gap-count-request.json");
        let mut v: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        v["source_tracks"].as_array_mut().unwrap().truncate(2);
        v["source_tracks"][0]["database_file"] = serde_json::json!("same.flac");
        v["source_tracks"][1]["database_file"] = serde_json::json!("same.flac");
        v["repeat_windows"] = serde_json::json!({"artist":0,"album":0,"track":2});
        v["extension"] = serde_json::json!({"mode":"exact_count", "max_tracks_per_gap":1, "additional_track_count":1});
        let impossible: Request = serde_json::from_value(v.clone()).unwrap();
        assert_eq!(
            preflight_fixed_gap_repeat_budget(&impossible)
                .unwrap_err()
                .code,
            "EXACT_COUNT_SOURCE_REPEAT_CONFLICT"
        );
        v["repeat_windows"]["track"] = serde_json::json!(1);
        let possible: Request = serde_json::from_value(v.clone()).unwrap();
        assert!(preflight_fixed_gap_repeat_budget(&possible).is_ok());
        v["route"]["ordering_policy"] = serde_json::json!("optimize_order");
        v["repeat_windows"]["track"] = serde_json::json!(2);
        let optimized: Request = serde_json::from_value(v).unwrap();
        assert!(preflight_fixed_gap_repeat_budget(&optimized).is_ok());
    }

    #[test]
    fn round_trip_preflight_accounts_for_both_repeat_boundaries() {
        let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
        let path = repository.join("fixtures/synthetic/automatic-bridge-request.json");
        let mut value: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        value["source_tracks"] = serde_json::json!([
            {"id":"start", "artist":"A", "album":"Album"},
            {"id":"destination", "artist":"A", "album":"Album"},
            {"id":"rejoin", "artist":"A", "album":"Album"}
        ]);
        value["history_tracks"] = serde_json::json!([]);
        value["route"]["start_track_id"] = serde_json::json!("start");
        value["route"]["destination_track_id"] = serde_json::json!("destination");
        value["route"]["destination_track_ids"] = serde_json::json!([]);
        value["route"]["rejoin_track_id"] = serde_json::json!("rejoin");
        value["repeat_windows"] = serde_json::json!({"artist":5,"album":10,"track":0});
        value["extension"]["mode"] = serde_json::json!("destination_route");
        value["extension"]["destination_mode"] = serde_json::json!("automatic");
        value["extension"]["max_added_tracks"] = serde_json::json!(4);
        let request: Request = serde_json::from_value(value.clone()).unwrap();
        let failure = preflight_destination_repeat_budget(&request).unwrap_err();
        assert_eq!(failure.code, "DESTINATION_ROUTE_BUDGET_UNSATISFIABLE");
        assert!(failure.message.contains("at least 20 intermediate tracks"));
        value["extension"]["max_added_tracks"] = serde_json::json!(20);
        let feasible: Request = serde_json::from_value(value.clone()).unwrap();
        assert!(preflight_destination_repeat_budget(&feasible).is_ok());

        value["extension"]["destination_mode"] = serde_json::json!("exact");
        value["extension"]["additional_track_count"] = serde_json::json!(19);
        let exact_short: Request = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(
            preflight_destination_repeat_budget(&exact_short)
                .unwrap_err()
                .code,
            "DESTINATION_ROUTE_BUDGET_UNSATISFIABLE"
        );
        value["extension"]["additional_track_count"] = serde_json::json!(20);
        let exact_feasible: Request = serde_json::from_value(value.clone()).unwrap();
        assert!(preflight_destination_repeat_budget(&exact_feasible).is_ok());

        value["source_tracks"] = serde_json::json!([
            {"id":"start", "artist":"A", "album":"Album"},
            {"id":"destination", "artist":"A", "album":"Album"},
            {"id":"album-last", "artist":"B", "album":"Other"},
            {"id":"rejoin", "artist":"C", "album":"Third"}
        ]);
        value["route"]["destination_track_ids"] = serde_json::json!(["destination", "album-last"]);
        value["extension"]["additional_track_count"] = serde_json::json!(10);
        let block_feasible: Request = serde_json::from_value(value).unwrap();
        assert!(preflight_destination_repeat_budget(&block_feasible).is_ok());
    }

    #[test]
    fn shared_candidate_genre_filter_excludes_christmas_and_unrelated_groups() {
        let library = Library {
            metadata: vec![
                LibraryMetadata {
                    row_id: 1,
                    file: "source-a.flac".to_owned(),
                    title_key: "source a".to_owned(),
                    genres: genres(&["alternative"]),
                },
                LibraryMetadata {
                    row_id: 2,
                    file: "source-b.flac".to_owned(),
                    title_key: "source b".to_owned(),
                    genres: genres(&["hard rock"]),
                },
                LibraryMetadata {
                    row_id: 3,
                    file: "christmas.flac".to_owned(),
                    title_key: "christmas".to_owned(),
                    genres: genres(&["christmas"]),
                },
                LibraryMetadata {
                    row_id: 4,
                    file: "jazz.flac".to_owned(),
                    title_key: "jazz".to_owned(),
                    genres: genres(&["jazz"]),
                },
            ],
            tracks: Vec::new(),
        };
        let filter = CandidateGenreFilter::prepare(
            &GenrePolicySettings {
                restrict_genres: true,
                exclude_christmas: true,
                genre_groups: vec![
                    vec!["Alternative".to_owned(), "Hard Rock".to_owned()],
                    vec!["Christmas".to_owned()],
                    vec!["Jazz".to_owned()],
                ],
                match_all_genres: false,
                use_track_genre: false,
            },
            &library,
            &[0, 1],
        )
        .unwrap();
        assert_eq!(
            filter.rejection_reason(&library.metadata(2).genres),
            Some(bliss_mixer_core::genre::GenreRejection::Christmas)
        );
        assert_eq!(
            filter.rejection_reason(&library.metadata(3).genres),
            Some(bliss_mixer_core::genre::GenreRejection::Genre)
        );
        let artifact = filter.artifact(1, 1).unwrap();
        assert_eq!(artifact.reference_track_count, 2);
        assert_eq!(artifact.acceptable_genre_count, 2);
        assert_eq!(artifact.genre_excluded_count, 1);
        assert_eq!(artifact.christmas_excluded_count, 1);
    }

    #[test]
    fn cautious_destination_trigger_detects_strong_model_disagreement() {
        let disagreement = destination_model_disagreement(0.597, [0.184, 0.481]);
        assert!((disagreement - 0.413).abs() < 1e-12);
        assert!(cautious_disagreement_trigger("cautious", disagreement));
        assert!(!cautious_disagreement_trigger("normal", disagreement));
        assert!(cautious_disagreement_trigger(
            "cautious",
            DESTINATION_MODEL_DISAGREEMENT_THRESHOLD
        ));
        assert_eq!(destination_model_disagreement(0.597, []), 0.0);
    }

    #[test]
    fn destination_best_effort_requires_a_meaningful_direct_improvement() {
        let quality = |worst_percentile: f64, percentile_sum: f64, worst_transition: f64| {
            DestinationConsensusQuality {
                governing: AdjacentRouteQuality {
                    legs: Vec::new(),
                    transition_sum: worst_transition,
                    worst_transition,
                    worst_percentile,
                },
                worst_percentile,
                percentile_sum,
            }
        };
        let direct = quality(0.90, 1.40, 9.0);
        let marginal_bridge = quality(0.895, 1.20, 8.0);
        let useful_bridge = quality(0.88, 1.30, 8.5);

        assert!(!destination_bridge_meaningfully_improves_direct(
            0.90, 0.895
        ));
        assert!(destination_bridge_meaningfully_improves_direct(0.90, 0.89));
        assert!(destination_bridge_meaningfully_improves_direct(0.90, 0.75));
        assert!(!destination_bridge_meaningfully_improves_direct(0.40, 0.45));
        assert!(!destination_best_effort_candidate_is_better(
            true,
            1,
            &marginal_bridge,
            0,
            &direct,
        ));
        assert!(destination_best_effort_candidate_is_better(
            false,
            1,
            &marginal_bridge,
            0,
            &direct,
        ));
        assert!(destination_best_effort_candidate_is_better(
            true,
            2,
            &useful_bridge,
            0,
            &direct,
        ));
    }

    #[test]
    fn destination_route_reports_searched_direct_retention_even_when_target_is_met() {
        assert_eq!(
            destination_route_outcome_reason(true, 0, 4, true),
            Some("no-beneficial-bridge-over-direct"),
            "cautious search may retain the direct route even when the quality target is met",
        );
        assert_eq!(
            destination_route_outcome_reason(true, 0, 4, false),
            Some("no-beneficial-bridge-over-direct"),
            "direct best-effort fallback keeps the same explicit reason",
        );
        assert_eq!(
            destination_route_outcome_reason(false, 0, 4, false),
            Some("quality-target-not-reached"),
        );
        assert_eq!(destination_route_outcome_reason(true, 1, 4, true), None);
    }

    #[test]
    fn destination_route_search_stats_are_aggregated_across_options() {
        let option = |added_track_count, evaluated_states, retained_states| {
            preview::DestinationRouteOption {
                added_track_count,
                selection: preview::ExactSelection {
                    requested_added_tracks: added_track_count,
                    final_route: None,
                    decisions: Vec::new(),
                    endpoint_decisions: Vec::new(),
                    stats: preview::ExactSearchStats {
                        max_tracks_per_gap: 4,
                        evaluated_states,
                        retained_states,
                        maximum_additions_found: added_track_count,
                        structural_upper_bound: 7,
                    },
                },
                adjacent_transition_sum: 0.0,
                adjacent_worst_transition: 0.0,
            }
        };
        let stats = aggregate_destination_option_stats(&[option(0, 1, 1), option(2, 18, 5)], 4);
        assert_eq!(stats.max_tracks_per_gap, 4);
        assert_eq!(stats.evaluated_states, 19);
        assert_eq!(stats.retained_states, 6);
        assert_eq!(stats.maximum_additions_found, 2);
        assert_eq!(stats.structural_upper_bound, 7);
    }

    #[test]
    fn usage_mentions_the_supported_commands() {
        assert!(usage().contains("version"));
        assert!(usage().contains("validate"));
        assert!(usage().contains("score"));
        assert!(usage().contains("route"));
        assert!(usage().contains("bridge"));
        assert!(usage().contains("--timings"));
        assert!(usage().contains("--cache-dir"));
        assert!(usage().contains("--progress"));
        assert!(usage().contains("--trusted-request"));
        assert_eq!(default_parallel_workers(1), 1);
        assert_eq!(default_parallel_workers(2), 1);
        assert_eq!(default_parallel_workers(4), 3);
    }

    #[test]
    fn invalid_track_identity_artifacts_fall_back_without_disabling_the_request() {
        let absent = load_optional_track_identity_snapshot(None);
        assert_eq!(absent.state, "not_supplied");
        assert!(absent.snapshot.is_none());

        let schema_mismatch = Artifact {
            path: "unused.sqlite".to_owned(),
            sha256: None,
            schema_identity: Some("unknown-identities-v1".to_owned()),
            cache_identity: None,
        };
        let fallback = load_optional_track_identity_snapshot(Some(&schema_mismatch));
        assert_eq!(fallback.state, "fallback_schema_mismatch");
        assert!(fallback.snapshot.is_none());

        let missing_path = std::env::temp_dir().join(format!(
            "bliss-playlist-optimizer-missing-identities-{}.sqlite",
            std::process::id()
        ));
        let missing = Artifact {
            path: missing_path.to_string_lossy().into_owned(),
            sha256: None,
            schema_identity: Some("lyrion-track-identities-v1".to_owned()),
            cache_identity: None,
        };
        let fallback = load_optional_track_identity_snapshot(Some(&missing));
        assert_eq!(fallback.state, "fallback_artifact_invalid");
        assert!(fallback.snapshot.is_none());

        let invalid_path = std::env::temp_dir().join(format!(
            "bliss-playlist-optimizer-invalid-identities-{}.sqlite",
            std::process::id()
        ));
        fs::write(&invalid_path, b"not a SQLite snapshot").unwrap();
        let invalid = Artifact {
            path: invalid_path.to_string_lossy().into_owned(),
            sha256: None,
            schema_identity: Some("lyrion-track-identities-v1".to_owned()),
            cache_identity: None,
        };
        let fallback = load_optional_track_identity_snapshot(Some(&invalid));
        assert_eq!(fallback.state, "fallback_snapshot_invalid");
        assert!(fallback.snapshot.is_none());
        assert!(fallback.sha256.is_some());
        let _ = fs::remove_file(invalid_path);
    }

    #[test]
    fn trusted_request_is_explicit_and_limited_to_runtime_commands() {
        let args = vec![
            "bridge".to_owned(),
            "--request".to_owned(),
            "request.json".to_owned(),
            "--trusted-request".to_owned(),
        ];
        let (_, _, options) = parse_request_command(&args).unwrap();
        assert!(!options.validate_contracts);

        let validate_args = vec![
            "validate".to_owned(),
            "--request".to_owned(),
            "request.json".to_owned(),
            "--trusted-request".to_owned(),
        ];
        assert!(parse_request_command(&validate_args).is_none());
    }

    #[test]
    fn trusted_repeat_window_repair_rejects_incompatible_known_fields() {
        let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
        let original = std::env::current_dir().unwrap();
        std::env::set_current_dir(repository).unwrap();
        let source = repository.join("fixtures/synthetic/fixed-gap-count-request.json");
        let mut request: Value = serde_json::from_slice(&fs::read(source).unwrap()).unwrap();
        request["extension"] = serde_json::json!({
            "mode": "repeat_window_repair",
            "max_added_tracks": 4,
            "additional_track_count": 2,
            "candidate_limit": 16,
            "shortlist_limit": 256,
            "gap_context_mode": "rolling"
        });
        let temporary = std::env::temp_dir().join(format!(
            "bliss-playlist-optimizer-trusted-repair-fields-{}.json",
            std::process::id()
        ));
        fs::write(&temporary, serde_json::to_vec_pretty(&request).unwrap()).unwrap();
        let failure = analyze_bridge_request_with_options(
            &temporary,
            &RuntimeOptions {
                timings: false,
                cache_dir: None,
                progress_path: None,
                validate_contracts: false,
            },
        )
        .unwrap_err();
        let _ = fs::remove_file(temporary);
        std::env::set_current_dir(original).unwrap();

        assert_eq!(failure.code, "REPEAT_WINDOW_REPAIR_FIELDS_INVALID");
        assert!(failure.message.contains("additional_track_count"));
    }

    #[test]
    fn version_metadata_advertises_v3_reader_lifecycle() {
        let metadata: Value = serde_json::from_str(&version_metadata_json()).unwrap();
        assert_eq!(metadata["guidance_v3_reader_lifecycle_v1"], true);
        assert_eq!(metadata["guidance_provider_env_v1"], true);
    }

    #[test]
    fn version_metadata_advertises_guidance_spi_v2() {
        assert!(version_metadata_json().contains("\"guidance_spi_v2\":true"));
        assert!(version_metadata_json().contains("\"fixed_gap_count_v1\":true"));
        assert!(version_metadata_json().contains("\"repeat_window_repair_v1\":true"));
        assert!(version_metadata_json().contains("\"duration_extension_v1\":true"));
        assert!(version_metadata_json().contains("\"automatic_improvement_v1\":true"));
        assert!(version_metadata_json().contains("\"bounded_signal_families_v1\":true"));
    }

    #[test]
    fn automatic_improvement_contract_accepts_independent_goals() {
        let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
        let source = repository.join("fixtures/synthetic/fixed-gap-count-request.json");
        let mut request: Value = serde_json::from_slice(&fs::read(source).unwrap()).unwrap();
        for (spacing, smoothing) in [(true, false), (false, true), (true, true)] {
            request["extension"] = serde_json::json!({
                "mode": "automatic_improvement",
                "satisfy_repeat_windows": spacing,
                "smooth_transitions": smoothing,
                "max_added_tracks": 4,
                "trigger_percentile": 0.7
            });
            assert!(validate_json(&request, REQUEST_SCHEMA, "request").is_ok());
            assert!(serde_json::from_value::<Request>(request.clone()).is_ok());
        }
    }

    #[test]
    fn automatic_improvement_contract_rejects_no_goals() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/synthetic/fixed-gap-count-request.json");
        let mut request: Value = serde_json::from_slice(&fs::read(source).unwrap()).unwrap();
        request["extension"] = serde_json::json!({
            "mode": "automatic_improvement",
            "satisfy_repeat_windows": true,
            "smooth_transitions": false,
            "max_added_tracks": 4,
            "trigger_percentile": 0.7
        });
        assert!(validate_json(&request, REQUEST_SCHEMA, "request").is_ok());
        request["extension"]["satisfy_repeat_windows"] = Value::Bool(false);
        assert!(validate_json(&request, REQUEST_SCHEMA, "request").is_err());
    }

    #[test]
    fn automatic_improvement_contract_rejects_unrelated_extension_fields() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/synthetic/fixed-gap-count-request.json");
        let mut request: Value = serde_json::from_slice(&fs::read(source).unwrap()).unwrap();
        request["extension"] = serde_json::json!({
            "mode": "automatic_improvement", "satisfy_repeat_windows": true,
            "smooth_transitions": false, "max_added_tracks": 3, "tracks_per_gap": 1
        });
        assert!(validate_json(&request, REQUEST_SCHEMA, "request").is_err());
    }

    #[test]
    fn trusted_automatic_improvement_rejects_disabled_goals_before_loading_data() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/synthetic/fixed-gap-count-request.json");
        let mut request: Value = serde_json::from_slice(&fs::read(source).unwrap()).unwrap();
        request["extension"] = serde_json::json!({
            "mode": "automatic_improvement", "satisfy_repeat_windows": false,
            "smooth_transitions": false, "max_added_tracks": 0, "trigger_percentile": 0.7
        });
        request["artifacts"]["database"]["path"] = Value::from("does-not-exist.db");
        let temporary = std::env::temp_dir().join(format!(
            "bliss-automatic-improvement-trusted-invalid-{}.json",
            std::process::id()
        ));
        fs::write(&temporary, serde_json::to_vec(&request).unwrap()).unwrap();
        let error = analyze_bridge_request_with_options(
            &temporary,
            &RuntimeOptions {
                timings: false,
                cache_dir: None,
                progress_path: None,
                validate_contracts: false,
            },
        )
        .unwrap_err();
        let _ = fs::remove_file(temporary);
        assert_eq!(error.code, "AUTOMATIC_IMPROVEMENT_INVALID");
    }

    #[test]
    fn automatic_improvement_smoothing_only_accepts_a_valid_source() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/synthetic/preserve-automatic-request.json");
        let mut request: Value = serde_json::from_slice(&fs::read(source).unwrap()).unwrap();
        request["extension"] = serde_json::json!({
            "mode": "automatic_improvement",
            "satisfy_repeat_windows": false,
            "smooth_transitions": true,
            "max_added_tracks": 1,
            "trigger_percentile": 0.7,
            "gap_context_mode": "frozen"
        });
        let temporary = std::env::temp_dir().join(format!(
            "bliss-automatic-improvement-smoothing-{}.json",
            std::process::id()
        ));
        fs::write(&temporary, serde_json::to_vec(&request).unwrap()).unwrap();
        let result = analyze_bridge_request(&temporary);
        let _ = fs::remove_file(temporary);
        let artifact = serde_json::to_value(result.unwrap()).unwrap();
        assert_eq!(
            artifact["selection_preview"]["mode"],
            "automatic_improvement"
        );
        assert_eq!(artifact["selection_preview"]["spacing_additions"], 0);
        assert_eq!(artifact["scoring_provenance"]["gap_context_mode"], "frozen");
        assert!(artifact["selection_preview"]["repeat_windows_satisfied"]
            .as_bool()
            .unwrap());
    }

    #[test]
    fn automatic_improvement_spacing_only_repairs_repeats() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/synthetic/fixed-gap-count-request.json");
        let mut request: Value = serde_json::from_slice(&fs::read(source).unwrap()).unwrap();
        request["extension"] = serde_json::json!({
            "mode": "automatic_improvement",
            "satisfy_repeat_windows": true,
            "smooth_transitions": false,
            "max_added_tracks": 2,
            "candidate_limit": 16,
            "shortlist_limit": 256
        });
        request["repeat_windows"]["artist"] = Value::from(2);
        request["source_tracks"][1]["artist"] = request["source_tracks"][0]["artist"].clone();
        for position in [0, 1] {
            request["source_tracks"][position]["artist_identity_keys"] =
                serde_json::json!(["artist-mbid:repeat-conflict"]);
            request["source_tracks"][position]["primary_artist_identity_key"] =
                Value::from("artist-mbid:repeat-conflict");
        }
        let temporary = std::env::temp_dir().join(format!(
            "bliss-automatic-improvement-spacing-{}.json",
            std::process::id()
        ));
        fs::write(&temporary, serde_json::to_vec(&request).unwrap()).unwrap();
        let result = analyze_bridge_request(&temporary);
        let _ = fs::remove_file(temporary);
        let artifact = serde_json::to_value(result.unwrap()).unwrap();
        assert_eq!(artifact["selection_preview"]["spacing_additions"], 2);
        assert_eq!(artifact["selection_preview"]["smoothing_additions"], 0);
        assert_eq!(artifact["selection_preview"]["added_track_count"], 2);
        assert!(artifact["selection_preview"]["repeat_windows_satisfied"]
            .as_bool()
            .unwrap());
    }

    #[test]
    fn automatic_improvement_spacing_only_accepts_an_already_valid_source() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/synthetic/fixed-gap-count-request.json");
        let mut request: Value = serde_json::from_slice(&fs::read(source).unwrap()).unwrap();
        request["extension"] = serde_json::json!({
            "mode": "automatic_improvement",
            "satisfy_repeat_windows": true,
            "smooth_transitions": false,
            "max_added_tracks": 2
        });
        request["repeat_windows"]["artist"] = Value::from(0);
        request["repeat_windows"]["album"] = Value::from(0);
        let temporary = std::env::temp_dir().join(format!(
            "bliss-automatic-improvement-valid-{}.json",
            std::process::id()
        ));
        fs::write(&temporary, serde_json::to_vec(&request).unwrap()).unwrap();
        let result = analyze_bridge_request(&temporary);
        let _ = fs::remove_file(temporary);
        let artifact = serde_json::to_value(result.unwrap()).unwrap();
        assert_eq!(artifact["selection_preview"]["added_track_count"], 0);
        assert!(artifact["selection_preview"]["repeat_windows_satisfied"]
            .as_bool()
            .unwrap());
    }

    #[test]
    fn automatic_improvement_combines_spacing_and_smoothing_with_one_budget() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/synthetic/fixed-gap-count-request.json");
        let mut request: Value = serde_json::from_slice(&fs::read(source).unwrap()).unwrap();
        request["extension"] = serde_json::json!({
            "mode": "automatic_improvement",
            "satisfy_repeat_windows": true,
            "smooth_transitions": true,
            "max_added_tracks": 3,
            "trigger_percentile": 0.0,
            "candidate_limit": 16,
            "shortlist_limit": 256
        });
        request["repeat_windows"]["artist"] = Value::from(2);
        request["source_tracks"][1]["artist"] = request["source_tracks"][0]["artist"].clone();
        for position in [0, 1] {
            request["source_tracks"][position]["artist_identity_keys"] =
                serde_json::json!(["artist-mbid:repeat-conflict"]);
            request["source_tracks"][position]["primary_artist_identity_key"] =
                Value::from("artist-mbid:repeat-conflict");
        }
        let temporary = std::env::temp_dir().join(format!(
            "bliss-automatic-improvement-both-{}.json",
            std::process::id()
        ));
        fs::write(&temporary, serde_json::to_vec(&request).unwrap()).unwrap();
        let result = analyze_bridge_request(&temporary);
        let _ = fs::remove_file(temporary);
        let artifact = serde_json::to_value(result.unwrap()).unwrap();
        let preview = &artifact["selection_preview"];
        assert_eq!(preview["spacing_additions"], 2);
        assert_eq!(preview["minimum_spacing_selected"], true);
        validate_json(
            &artifact,
            include_str!("../schemas/bridge-analysis-artifact-v1.schema.json"),
            "bridge artifact",
        )
        .expect("the complete combined result must satisfy the published schema");
        assert_eq!(
            preview["addition_reasons"].as_array().unwrap().len(),
            preview["added_track_count"].as_u64().unwrap() as usize
        );
        assert_eq!(
            preview["addition_reasons"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|entry| entry["reason"] == "spacing")
                .count(),
            2
        );
        assert_eq!(
            preview["addition_reasons"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|entry| entry["reason"] == "smoothing")
                .count(),
            1
        );
        assert!(
            preview["smoothing_additions"].as_u64().unwrap() > 0,
            "the fixture must exercise smoothing after a spacing insertion"
        );
        let selected = preview["decisions"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|decision| decision["reason"] == "selected")
            .collect::<Vec<_>>();
        let spacing_ids = selected
            .iter()
            .take(2)
            .map(|decision| {
                decision["selected_bridge"]["candidate_id"]
                    .as_str()
                    .unwrap()
            })
            .collect::<Vec<_>>();
        assert!(
            selected.iter().skip(2).any(|decision| {
                spacing_ids.contains(&decision["left_track_id"].as_str().unwrap())
                    || spacing_ids.contains(&decision["right_track_id"].as_str().unwrap())
            }),
            "a smoothing decision must use a newly inserted spacing track as an anchor"
        );
        assert!(preview["added_track_count"].as_u64().unwrap() <= 3);
        assert_eq!(
            preview["added_track_count"].as_u64().unwrap(),
            preview["spacing_additions"].as_u64().unwrap()
                + preview["smoothing_additions"].as_u64().unwrap()
        );
        assert!(preview["repeat_windows_satisfied"].as_bool().unwrap());
    }

    #[test]
    fn automatic_improvement_reserves_the_full_budget_for_required_spacing() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/synthetic/fixed-gap-count-request.json");
        let mut request: Value = serde_json::from_slice(&fs::read(source).unwrap()).unwrap();
        request["extension"] = serde_json::json!({
            "mode": "automatic_improvement", "satisfy_repeat_windows": true,
            "smooth_transitions": true, "max_added_tracks": 2,
            "trigger_percentile": 0.0, "candidate_limit": 16, "shortlist_limit": 256
        });
        request["repeat_windows"]["artist"] = Value::from(2);
        request["source_tracks"][1]["artist"] = request["source_tracks"][0]["artist"].clone();
        for position in [0, 1] {
            request["source_tracks"][position]["artist_identity_keys"] =
                serde_json::json!(["artist-mbid:repeat-conflict"]);
            request["source_tracks"][position]["primary_artist_identity_key"] =
                Value::from("artist-mbid:repeat-conflict");
        }
        let temporary = std::env::temp_dir().join(format!(
            "bliss-automatic-improvement-budget-{}.json",
            std::process::id()
        ));
        fs::write(&temporary, serde_json::to_vec(&request).unwrap()).unwrap();
        let result = analyze_bridge_request(&temporary);
        let _ = fs::remove_file(temporary);
        let artifact = serde_json::to_value(result.unwrap()).unwrap();
        assert_eq!(artifact["selection_preview"]["spacing_additions"], 2);
        assert_eq!(artifact["selection_preview"]["smoothing_additions"], 0);
        assert_eq!(artifact["selection_preview"]["added_track_count"], 2);
    }

    #[test]
    fn automatic_improvement_fails_without_partial_result_when_spacing_exceeds_budget() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/synthetic/fixed-gap-count-request.json");
        let mut request: Value = serde_json::from_slice(&fs::read(source).unwrap()).unwrap();
        request["extension"] = serde_json::json!({
            "mode": "automatic_improvement", "satisfy_repeat_windows": true,
            "smooth_transitions": true, "max_added_tracks": 1,
            "trigger_percentile": 0.0, "candidate_limit": 16, "shortlist_limit": 256
        });
        request["repeat_windows"]["artist"] = Value::from(2);
        request["source_tracks"][1]["artist"] = request["source_tracks"][0]["artist"].clone();
        for position in [0, 1] {
            request["source_tracks"][position]["artist_identity_keys"] =
                serde_json::json!(["artist-mbid:repeat-conflict"]);
            request["source_tracks"][position]["primary_artist_identity_key"] =
                Value::from("artist-mbid:repeat-conflict");
        }
        let temporary = std::env::temp_dir().join(format!(
            "bliss-automatic-improvement-insufficient-{}.json",
            std::process::id()
        ));
        fs::write(&temporary, serde_json::to_vec(&request).unwrap()).unwrap();
        let result = analyze_bridge_request(&temporary);
        let _ = fs::remove_file(temporary);
        let failure = result.expect_err("a partial repair must not be returned");
        assert_eq!(failure.code, "REPEAT_WINDOW_REPAIR_BUDGET_INSUFFICIENT");
    }

    #[test]
    fn automatic_improvement_smooths_even_when_spacing_is_unnecessary() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/synthetic/preserve-automatic-request.json");
        let mut request: Value = serde_json::from_slice(&fs::read(source).unwrap()).unwrap();
        request["extension"] = serde_json::json!({
            "mode": "automatic_improvement",
            "satisfy_repeat_windows": true,
            "smooth_transitions": true,
            "max_added_tracks": 1,
            "trigger_percentile": 0.0
        });
        request["repeat_windows"]["artist"] = Value::from(0);
        request["repeat_windows"]["album"] = Value::from(0);
        let temporary = std::env::temp_dir().join(format!(
            "bliss-automatic-improvement-no-spacing-{}.json",
            std::process::id()
        ));
        fs::write(&temporary, serde_json::to_vec(&request).unwrap()).unwrap();
        let result = analyze_bridge_request(&temporary);
        let _ = fs::remove_file(temporary);
        let artifact = serde_json::to_value(result.unwrap()).unwrap();
        let preview = &artifact["selection_preview"];
        assert_eq!(preview["spacing_additions"], 0);
        assert_eq!(preview["smoothing_additions"], 1);
        assert!(preview["repeat_windows_satisfied"].as_bool().unwrap());
    }

    #[test]
    fn route_command_writes_progress_sidecar() {
        let progress_path = std::env::temp_dir().join(format!(
            "bliss-playlist-optimizer-progress-{}-route.json",
            std::process::id()
        ));
        let _ = fs::remove_file(&progress_path);
        let options = RuntimeOptions {
            timings: false,
            cache_dir: None,
            progress_path: Some(progress_path.clone()),
            validate_contracts: true,
        };

        optimize_route_request_with_options(
            Path::new("examples/reorder-only-request.json"),
            &options,
        )
        .unwrap();

        let progress: Value = serde_json::from_slice(&fs::read(&progress_path).unwrap()).unwrap();
        assert_eq!(progress["schema_version"], 1);
        assert_eq!(progress["program"], PROGRAM);
        assert_eq!(progress["version"], VERSION);
        assert_eq!(progress["stage"], "completed");
        assert_eq!(progress["msg"], "Optimization finished");
        let _ = fs::remove_file(progress_path);
    }

    #[test]
    fn counted_progress_heartbeat_keeps_gap_counters_visible() {
        let progress_path = std::env::temp_dir().join(format!(
            "bliss-playlist-optimizer-progress-{}-fixed-gap.json",
            std::process::id()
        ));
        let _ = fs::remove_file(&progress_path);
        let reporter = ProgressReporter::new(Some(progress_path.clone()));
        let heartbeat = reporter.dynamic_counted_heartbeat(
            "bridge_selection",
            Duration::from_millis(10),
            || ProgressHeartbeatUpdate {
                message: "Searching source gap 2 of 7; 1 gap completed".to_owned(),
                current: Some(1),
                total: Some(7),
            },
        );
        // A busy test runner may not schedule the heartbeat within 30 ms.
        // Wait for an actual complete progress artifact, with a bounded timeout.
        let deadline = Instant::now() + Duration::from_secs(5);
        let progress: Value = loop {
            if let Ok(bytes) = fs::read(&progress_path) {
                if let Ok(progress) = serde_json::from_slice(&bytes) {
                    break progress;
                }
            }
            assert!(
                Instant::now() < deadline,
                "heartbeat did not publish progress"
            );
            thread::sleep(Duration::from_millis(10));
        };
        drop(heartbeat);

        assert_eq!(progress["stage"], "bridge_selection");
        assert_eq!(
            progress["msg"],
            "Searching source gap 2 of 7; 1 gap completed"
        );
        assert_eq!(progress["current"], 1);
        assert_eq!(progress["total"], 7);
        assert_eq!(progress["percent"], 100.0 / 7.0);
        let _ = fs::remove_file(progress_path);
    }

    #[test]
    fn fixed_gap_progress_describes_the_active_inner_path_search() {
        let update = FixedGapProgressSnapshot {
            phase: multi_gap::FixedGapProgressPhase::Searching,
            gap: 1,
            total_gaps: 7,
            completed_gaps: 0,
            evaluated_states: 1,
            retained_states: 1,
            addition_budget: Some(45),
            maximum_addition_budget: Some(65),
            path_progress: Some(multi_gap::FixedGapPathProgress {
                route_state: 1,
                total_route_states: 1,
                requested_intermediates: 6,
                max_intermediates: 10,
                completed_layers: 3,
                total_layers: 6,
                evaluated_states: 123,
                retained_states: 17,
            }),
        }
        .update();

        assert_eq!(
            update.message,
            "Searching source gap 1 of 7; addition budget 45/65; route state 1/1; testing 6 intermediates (6/10), layer 3/6; 123 path states evaluated, 17 retained"
        );
        assert_eq!(update.current, Some(0));
        assert_eq!(update.total, Some(7));
    }

    #[test]
    fn fixed_matrix_index_matches_core_pairwise_distance() {
        let tracks = (0..4)
            .map(|track| route::RouteTrack {
                features: std::array::from_fn(|feature| {
                    (track + 1) as f32 * (feature + 2) as f32 / 97.0
                }),
                artist_key: format!("artist-{track}"),
                artist_repeat_keys: Vec::new(),
                album_key: format!("album-{track}"),
            })
            .collect::<Vec<_>>();
        let mut matrix = Array2::<f32>::zeros((FEATURE_COUNT, FEATURE_COUNT));
        for feature in 0..FEATURE_COUNT {
            matrix[(feature, feature)] = 0.5 + feature as f32 / 50.0;
        }
        matrix[(0, 1)] = 0.07;
        matrix[(1, 0)] = 0.03;
        let index = FixedMatrixDistanceIndex::new(&tracks, &matrix);
        for left in 0..tracks.len() {
            for right in 0..tracks.len() {
                let expected = f64::from(adaptive_distance(
                    &tracks[left].features,
                    &tracks[right].features,
                    &matrix,
                ));
                let actual = index.distance(left, right);
                assert!(
                    (actual - expected).abs() < 1.0e-5,
                    "indexed distance {actual} differs from core distance {expected}"
                );
            }
        }
    }
    #[test]
    fn destination_prefilter_keeps_endpoint_and_midpoint_coverage() {
        let tracks = (0..10)
            .map(|position| route::RouteTrack {
                features: std::array::from_fn(
                    |feature| {
                        if feature == 0 {
                            position as f32
                        } else {
                            0.0
                        }
                    },
                ),
                artist_key: format!("artist-{position}"),
                artist_repeat_keys: Vec::new(),
                album_key: format!("album-{position}"),
            })
            .collect::<Vec<_>>();
        let matrix = Array2::<f32>::eye(FEATURE_COUNT);
        let index = FixedMatrixDistanceIndex::new(&tracks, &matrix);
        let candidates = (1..9).collect::<Vec<_>>();

        let selected = index.destination_prefilter(0, 9, &candidates, 4);

        assert_eq!(selected, vec![1, 8, 4, 5]);
        assert_eq!(selected, index.destination_prefilter(0, 9, &candidates, 4));
    }

    #[test]
    fn automatic_destination_route_accepts_a_qualified_direct_transition() {
        let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
        let request_path = repository.join("fixtures/synthetic/automatic-bridge-request.json");
        let mut request: Value = serde_json::from_slice(&fs::read(request_path).unwrap()).unwrap();
        request["job_id"] = Value::String("destination-route-direct-test".to_owned());
        request["route"]["ordering_policy"] = Value::String("queue_destination".to_owned());
        request["route"]["start_track_id"] = Value::String("track-04".to_owned());
        request["route"]["destination_track_id"] = Value::String("track-07".to_owned());
        request["route"]["search"]["restart_count"] = Value::from(0);
        request["extension"] = serde_json::json!({
            "mode": "destination_route",
            "destination_mode": "automatic",
            "candidate_limit": 8,
            "search_effort": "fast",
            "shortlist_limit": 256,
            "max_added_tracks": 4,
            "trigger_percentile": 1.0
        });
        request["selection"] = serde_json::json!({
            "variation_percent": 75,
            "generation_seed": 1234
        });

        let temporary = std::env::temp_dir().join(format!(
            "bliss-playlist-optimizer-destination-{}.json",
            std::process::id()
        ));
        let mut missing_mode = request.clone();
        missing_mode["extension"]
            .as_object_mut()
            .unwrap()
            .remove("destination_mode");
        fs::write(
            &temporary,
            serde_json::to_vec_pretty(&missing_mode).unwrap(),
        )
        .unwrap();
        let failure = analyze_bridge_request(&temporary).unwrap_err();
        assert_eq!(failure.code, "INVALID_REQUEST");

        fs::write(&temporary, serde_json::to_vec_pretty(&request).unwrap()).unwrap();
        let result = analyze_bridge_request(&temporary).unwrap();
        let _ = fs::remove_file(&temporary);

        assert_eq!(result.ordering_policy, "queue_destination");
        let SelectionPreviewArtifact::Exact(preview) = result.selection_preview else {
            panic!("destination route must return an exact-selection preview");
        };
        assert_eq!(preview.mode, "exact_count");
        assert_eq!(preview.added_track_count, 0);
        assert_eq!(preview.requested_added_tracks, 0);
        assert!(preview.feasible);
        assert_eq!(preview.final_sequence.unwrap().len(), 12);
        assert_eq!(preview.search.search_effort, Some("fast"));
        assert_eq!(preview.search.beam_width, 32);
        assert_eq!(preview.search.candidate_limit, 6);
        request["job_id"] = Value::String("destination-route-minimum-test".to_owned());
        request["extension"]["min_added_tracks"] = Value::from(2);
        fs::write(&temporary, serde_json::to_vec_pretty(&request).unwrap()).unwrap();
        let result = analyze_bridge_request(&temporary).unwrap();
        let _ = fs::remove_file(&temporary);
        let SelectionPreviewArtifact::Exact(preview) = result.selection_preview else {
            panic!("destination route must return an exact-selection preview");
        };
        assert_eq!(preview.added_track_count, 2);
        assert_eq!(preview.requested_added_tracks, 2);

        request["job_id"] = Value::String("destination-route-repeat-budget-test".to_owned());
        request["extension"]["min_added_tracks"] = Value::from(0);
        let destination = request["source_tracks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|track| track["id"] == "track-07")
            .unwrap()
            .clone();
        request["history_tracks"] = Value::Array(vec![destination]);
        fs::write(&temporary, serde_json::to_vec_pretty(&request).unwrap()).unwrap();
        let failure = analyze_bridge_request(&temporary).unwrap_err();
        let _ = fs::remove_file(temporary);
        assert_eq!(failure.code, "DESTINATION_ROUTE_BUDGET_UNSATISFIABLE");
        assert_eq!(
            failure.message,
            "destination repeat constraints require at least 89 intermediate tracks (track window 100 requires 89); configured maximum is 4"
        );
    }

    #[test]
    fn destination_route_can_visit_an_immutable_block_and_rejoin_the_queue() {
        let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
        let request_path = repository.join("fixtures/synthetic/automatic-bridge-request.json");
        let mut request: Value = serde_json::from_slice(&fs::read(request_path).unwrap()).unwrap();
        let all_sources = request["source_tracks"].as_array().unwrap().clone();
        let anchors = all_sources[all_sources.len() - 4..].to_vec();
        request["job_id"] = Value::String("destination-block-rejoin-test".to_owned());
        request["history_tracks"] = Value::Array(all_sources[..all_sources.len() - 4].to_vec());
        request["source_tracks"] = Value::Array(anchors.clone());
        request["route"]["ordering_policy"] = Value::String("queue_destination".to_owned());
        request["route"]["start_track_id"] = anchors[0]["id"].clone();
        request["route"]["destination_track_id"] = anchors[1]["id"].clone();
        request["route"]["destination_track_ids"] =
            Value::Array(vec![anchors[1]["id"].clone(), anchors[2]["id"].clone()]);
        request["route"]["rejoin_track_id"] = anchors[3]["id"].clone();
        request["route"]["search"]["restart_count"] = Value::from(0);
        request["repeat_windows"] = serde_json::json!({
            "artist": 0,
            "album": 0,
            "track": 0
        });
        request["extension"] = serde_json::json!({
            "mode": "destination_route",
            "destination_mode": "exact",
            "candidate_limit": 8,
            "search_effort": "fast",
            "shortlist_limit": 256,
            "max_added_tracks": 2,
            "additional_track_count": 2,
            "trigger_percentile": 0.7
        });
        request["selection"] = serde_json::json!({
            "variation_percent": 0,
            "generation_seed": 1234
        });

        let temporary = std::env::temp_dir().join(format!(
            "bliss-playlist-optimizer-destination-block-{}.json",
            std::process::id()
        ));
        fs::write(&temporary, serde_json::to_vec_pretty(&request).unwrap()).unwrap();
        let result = analyze_bridge_request(&temporary).unwrap();
        let _ = fs::remove_file(temporary);

        let SelectionPreviewArtifact::Exact(preview) = result.selection_preview else {
            panic!("destination-block route must return an exact-selection preview");
        };
        assert!(preview.feasible);
        assert_eq!(preview.added_track_count, 2);
        assert_eq!(preview.decisions.len(), 2);
        assert_eq!(
            preview.processing_order,
            "fixed-adjacent-layered-destination-block-and-rejoin-beam-search"
        );
        let sequence = preview.final_sequence.unwrap();
        let original_ids = sequence
            .iter()
            .filter(|entry| entry.kind == "original")
            .map(|entry| entry.track_id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(
            original_ids,
            anchors
                .iter()
                .map(|track| track["id"].as_str().unwrap())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            sequence.last().unwrap().track_id,
            anchors[3]["id"].as_str().unwrap()
        );
        let album_tracks = sequence
            .iter()
            .filter(|entry| {
                entry.track_id == anchors[1]["id"].as_str().unwrap()
                    || entry.track_id == anchors[2]["id"].as_str().unwrap()
            })
            .map(|entry| entry.track_id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(
            album_tracks,
            vec![
                anchors[1]["id"].as_str().unwrap(),
                anchors[2]["id"].as_str().unwrap(),
            ]
        );
        assert_eq!(preview.route_quality.unwrap().adjacent_legs.len(), 4);
    }

    #[test]
    fn destination_history_and_two_track_reference_are_supported() {
        fn destination_route_accepts_repeated_immutable_history() {
            let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
            let request_path = repository.join("fixtures/synthetic/automatic-bridge-request.json");
            let mut request: Value =
                serde_json::from_slice(&fs::read(request_path).unwrap()).unwrap();
            request["job_id"] = Value::String("destination-route-history-test".to_owned());
            let all_sources = request["source_tracks"].as_array().unwrap().clone();
            let endpoints = all_sources[all_sources.len() - 2..].to_vec();
            let mut history = all_sources[..all_sources.len() - 2].to_vec();
            history.push(history[0].clone());
            request["source_tracks"] = Value::Array(endpoints.clone());
            request["history_tracks"] = Value::Array(history.clone());
            request["route"]["ordering_policy"] = Value::String("queue_destination".to_owned());
            request["route"]["start_track_id"] = endpoints[0]["id"].clone();
            request["route"]["destination_track_id"] = endpoints[1]["id"].clone();
            request["route"]["search"]["restart_count"] = Value::from(0);
            request["extension"] = serde_json::json!({
                "mode": "destination_route",
                "destination_mode": "automatic",
                "candidate_limit": 8,
                "search_effort": "fast",
                "shortlist_limit": 256,
                "min_added_tracks": 0,
                "max_added_tracks": 4,
                "trigger_percentile": 1.0,
                "direct_transition_caution": "normal"
            });
            request["selection"] = serde_json::json!({
                "variation_percent": 25,
                "generation_seed": 1234
            });

            let temporary = std::env::temp_dir().join(format!(
                "bliss-playlist-optimizer-history-{}.json",
                std::process::id()
            ));
            fs::write(&temporary, serde_json::to_vec_pretty(&request).unwrap()).unwrap();
            let result = analyze_bridge_request(&temporary).unwrap();
            let _ = fs::remove_file(temporary);

            let SelectionPreviewArtifact::Exact(preview) = result.selection_preview else {
                panic!("destination route must return an exact-selection preview");
            };
            assert_eq!(preview.added_track_count, 0);
            assert_eq!(preview.final_sequence.unwrap().len(), 2);
            assert_eq!(preview.history_track_ids.len(), history.len());
            assert_eq!(
                preview.history_track_ids.first(),
                preview.history_track_ids.last(),
                "duplicate history identities are preserved rather than rejected"
            );
            let quality = preview.route_quality.as_ref().unwrap();
            assert_eq!(quality.matrix_role, "adaptive-context");
            assert_eq!(
                quality.model_selection.adaptive_algorithm.as_deref(),
                Some("blended(learned=20%)")
            );
            assert_eq!(quality.model_selection.configured_learned_percent, 20);
            assert_eq!(quality.model_selection.adaptive_seed_limit, 3);
            assert_eq!(quality.model_selection.adaptive_seed_track_ids.len(), 3);
            assert_eq!(
                quality
                    .model_selection
                    .adaptive_seed_track_ids
                    .last()
                    .unwrap(),
                endpoints[0]["id"].as_str().unwrap()
            );
            assert!(quality.model_selection.fallback_reason.is_none());
        }
        let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
        destination_route_accepts_repeated_immutable_history();
        let request_path = repository.join("fixtures/synthetic/automatic-bridge-request.json");
        let mut request: Value = serde_json::from_slice(&fs::read(request_path).unwrap()).unwrap();
        request["job_id"] = Value::String("two-track-destination-reference-test".to_owned());
        request["source_tracks"]
            .as_array_mut()
            .unwrap()
            .retain(|track| matches!(track["id"].as_str(), Some("track-01" | "track-12")));
        request["route"]["ordering_policy"] = Value::String("queue_destination".to_owned());
        request["route"]["start_track_id"] = Value::String("track-01".to_owned());
        request["route"]["destination_track_id"] = Value::String("track-12".to_owned());
        request["route"]["search"]["restart_count"] = Value::from(0);
        request["extension"] = serde_json::json!({
            "mode": "destination_route",
            "destination_mode": "automatic",
            "candidate_limit": 8,
            "shortlist_limit": 256,
            "max_added_tracks": 4,
            "trigger_percentile": 0.5
        });
        request["selection"] = serde_json::json!({
            "variation_percent": 0,
            "generation_seed": 1234
        });

        let temporary = std::env::temp_dir().join(format!(
            "bliss-playlist-optimizer-two-track-destination-{}.json",
            std::process::id()
        ));
        fs::write(&temporary, serde_json::to_vec_pretty(&request).unwrap()).unwrap();
        let result = analyze_bridge_request(&temporary).unwrap();

        request["extension"]["max_added_tracks"] = Value::from(0);
        fs::write(&temporary, serde_json::to_vec_pretty(&request).unwrap()).unwrap();
        let direct_fallback = analyze_bridge_request(&temporary).unwrap();
        let _ = fs::remove_file(temporary);
        let SelectionPreviewArtifact::Exact(direct_preview) = direct_fallback.selection_preview
        else {
            panic!("destination route must return an exact-selection preview");
        };
        assert_eq!(direct_preview.requested_added_tracks, 0);
        assert_eq!(direct_preview.added_track_count, 0);
        assert_eq!(direct_preview.quality_target_met, Some(false));
        assert_eq!(direct_preview.best_effort, Some(true));
        assert_eq!(
            direct_preview.best_effort_reason,
            Some("quality-target-not-reached")
        );
        let direct_quality = direct_preview.route_quality.as_ref().unwrap();
        assert_eq!(
            direct_preview.achieved_max_leg_percentile,
            Some(direct_quality.adjacent_worst_percentile)
        );
        assert_eq!(direct_quality.adjacent_legs.len(), 1);

        assert!(result.frozen_reference_count > 1);
        assert_eq!(result.gaps.len(), 1);
        assert!(
            result.gaps[0].direct_percentile > 0.5,
            "direct percentile was {}",
            result.gaps[0].direct_percentile
        );
        assert_eq!(result.gaps[0].triggering, Some(true));
        let SelectionPreviewArtifact::Exact(preview) = result.selection_preview else {
            panic!("destination route must return an exact-selection preview");
        };
        assert!(preview.requested_added_tracks > 0);
        assert!(preview.added_track_count > 0);
        assert!(preview.feasible);
        let quality = preview.route_quality.as_ref().unwrap();
        assert_eq!(quality.primary_metric, "fixed-matrix-adjacent-distance");
        assert_eq!(
            quality.reference_model,
            "source-relative-local-library-percentile"
        );
        assert_eq!(
            quality.model_selection.policy,
            "configured-adaptive-with-blissmixer-fallback"
        );
        assert_eq!(quality.matrix_role, "adaptive-context");
        assert_eq!(
            quality.model_selection.selected_matrix_role,
            quality.matrix_role
        );
        assert_eq!(
            quality.model_selection.adaptive_algorithm.as_deref(),
            Some("learned-matrix")
        );
        assert_eq!(
            quality.model_selection.adaptive_seed_track_ids,
            ["track-01"]
        );
        assert_eq!(quality.model_selection.configured_learned_percent, 20);
        assert!(quality.model_selection.fallback_reason.is_none());
        assert_eq!(quality.model_selection.direct_edge_models.len(), 2);
        assert!(quality
            .model_selection
            .direct_edge_models
            .iter()
            .any(|model| model.matrix_role == quality.matrix_role));
        assert_eq!(
            quality.adjacent_legs.len(),
            preview.final_sequence.as_ref().unwrap().len() - 1
        );
        assert_eq!(quality.secondary_models.len(), 1);
        let secondary = &quality.secondary_models[0];
        assert_ne!(secondary.matrix_role, quality.matrix_role);
        assert_eq!(secondary.adjacent_legs.len(), quality.adjacent_legs.len());
        assert!(secondary.adjacent_worst_percentile.is_finite());
        assert_eq!(preview.quality_target_met, Some(true));
        assert_eq!(preview.best_effort, Some(false));
        assert_eq!(preview.best_effort_reason, None);
        assert_eq!(preview.search.search_effort, Some("balanced"));
        assert_eq!(preview.search.beam_width, 64);
        assert_eq!(
            preview.achieved_max_leg_percentile,
            Some(quality.adjacent_worst_percentile)
        );
        assert!(quality.adjacent_worst_percentile <= 0.5);
        assert!(
            quality.adjacent_worst_transition < direct_quality.adjacent_worst_transition,
            "using the bridge budget must improve the adjacent bottleneck"
        );
    }

    #[test]
    fn destination_adaptive_context_uses_variance_then_static_fallback_without_a_learned_matrix() {
        let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
        let request_path = repository.join("fixtures/synthetic/automatic-bridge-request.json");
        let mut request: Value = serde_json::from_slice(&fs::read(request_path).unwrap()).unwrap();
        let all_sources = request["source_tracks"].as_array().unwrap().clone();
        let endpoints = all_sources[all_sources.len() - 2..].to_vec();
        request["job_id"] = Value::String("destination-variance-context-test".to_owned());
        request["source_tracks"] = Value::Array(endpoints.clone());
        request["history_tracks"] = Value::Array(vec![all_sources[0].clone()]);
        request["artifacts"]
            .as_object_mut()
            .unwrap()
            .remove("learned_matrix");
        request["route"]["ordering_policy"] = Value::String("queue_destination".to_owned());
        request["route"]["start_track_id"] = endpoints[0]["id"].clone();
        request["route"]["destination_track_id"] = endpoints[1]["id"].clone();
        request["route"]["search"]["restart_count"] = Value::from(0);
        request["extension"] = serde_json::json!({
            "mode": "destination_route",
            "destination_mode": "automatic",
            "candidate_limit": 8,
            "search_effort": "fast",
            "shortlist_limit": 256,
            "min_added_tracks": 0,
            "max_added_tracks": 0,
            "trigger_percentile": 1.0,
            "direct_transition_caution": "normal"
        });
        request["selection"] = serde_json::json!({
            "variation_percent": 0,
            "generation_seed": 1234
        });

        let temporary = std::env::temp_dir().join(format!(
            "bliss-playlist-optimizer-adaptive-fallback-{}.json",
            std::process::id()
        ));
        fs::write(&temporary, serde_json::to_vec_pretty(&request).unwrap()).unwrap();
        let variance_result = analyze_bridge_request(&temporary).unwrap();
        let SelectionPreviewArtifact::Exact(variance_preview) = variance_result.selection_preview
        else {
            panic!("destination route must return an exact-selection preview");
        };
        let variance_quality = variance_preview.route_quality.unwrap();
        assert_eq!(variance_quality.matrix_role, "adaptive-context");
        assert_eq!(
            variance_quality
                .model_selection
                .adaptive_algorithm
                .as_deref(),
            Some("variance-based")
        );
        assert_eq!(
            variance_quality
                .model_selection
                .adaptive_seed_track_ids
                .len(),
            2
        );
        assert!(variance_quality.model_selection.fallback_reason.is_none());

        request["job_id"] = Value::String("destination-static-fallback-test".to_owned());
        request["history_tracks"] = Value::Array(Vec::new());
        fs::write(&temporary, serde_json::to_vec_pretty(&request).unwrap()).unwrap();
        let fallback_result = analyze_bridge_request(&temporary).unwrap();
        let _ = fs::remove_file(temporary);
        let SelectionPreviewArtifact::Exact(fallback_preview) = fallback_result.selection_preview
        else {
            panic!("destination route must return an exact-selection preview");
        };
        let fallback_quality = fallback_preview.route_quality.unwrap();
        assert_eq!(fallback_quality.matrix_role, "static-weights");
        assert_eq!(
            fallback_quality
                .model_selection
                .adaptive_algorithm
                .as_deref(),
            Some("none")
        );
        assert_eq!(
            fallback_quality.model_selection.fallback_reason.as_deref(),
            Some("fewer-than-two-analyzed-seeds-and-no-learned-matrix")
        );
        assert_eq!(
            fallback_quality.model_selection.adaptive_seed_track_ids,
            [endpoints[0]["id"].as_str().unwrap()]
        );
    }

    #[test]
    fn duration_request_selects_candidates_from_a_hash_bound_inventory() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let source = root.join("fixtures/synthetic/automatic-bridge-request.json");
        let mut request: Value = serde_json::from_slice(&fs::read(source).unwrap()).unwrap();
        request["source_tracks"].as_array_mut().unwrap().truncate(2);
        request["route"]["ordering_policy"] = Value::from("preserve_order");
        request["route"]["search"]["restart_count"] = Value::from(0);
        request["repeat_windows"] = serde_json::json!({"artist":0,"album":0,"track":0});
        request["extension"] = serde_json::json!({"mode":"fixed_source_extension",
            "target_track_count":3, "duration_target":{"source_ms":120000,
            "minimum_ms":240000,"maximum_ms":240000}});
        request["artifacts"]["database"]["cache_identity"] = Value::from("duration-test");
        let db = BlissDatabase::open_read_only(
            request["artifacts"]["database"]["path"].as_str().unwrap(),
        )
        .unwrap();
        let library = load_usable_library(&db).unwrap();
        let rows = library
            .metadata
            .iter()
            .map(|entry| entry.row_id)
            .collect::<Vec<_>>();
        let identities = rows
            .iter()
            .map(|row| {
                serde_json::json!({"candidate_id": format!("bliss-row-{row}"),
            "row_id":row, "lms_urlmd5":format!("fixture-{row}"), "duration_ms":120000})
            })
            .collect::<Vec<_>>();
        let directory =
            std::env::temp_dir().join(format!("bcb-duration-request-{}", std::process::id()));
        fs::create_dir_all(&directory).unwrap();
        let inventory = serde_json::json!({"schema_version":1,"schema_identity":"lms-local-candidate-inventory-v1",
            "generated_at":0,"database_cache_identity":"duration-test","lms_scan_time":0,
            "lms_local_track_count":rows.len(),"usable_bliss_row_count":rows.len(),"allowed_row_ids":rows});
        let identity = serde_json::json!({"schema_identity":"eligible-candidate-identities-v1",
            "database_cache_identity":"duration-test","candidates":identities});
        for (key, name, kind, value) in [
            (
                "local_candidate_inventory",
                "inventory.json",
                "lms-local-candidate-inventory-v1",
                inventory,
            ),
            (
                "candidate_identities",
                "identities.json",
                "eligible-candidate-identities-v1",
                identity,
            ),
        ] {
            let path = directory.join(name);
            let bytes = serde_json::to_vec(&value).unwrap();
            fs::write(&path, &bytes).unwrap();
            request["artifacts"][key] = serde_json::json!({"path":path.to_string_lossy(),
                "sha256":format!("{:x}", Sha256::digest(&bytes)),"schema_identity":kind});
        }
        let request_path = directory.join("request.json");
        fs::write(&request_path, serde_json::to_vec(&request).unwrap()).unwrap();
        let artifact = analyze_bridge_request(&request_path).unwrap();
        let schema: Value = serde_json::from_str(include_str!(
            "../schemas/bridge-analysis-artifact-v1.schema.json"
        ))
        .unwrap();
        let validator = jsonschema::validator_for(&schema).unwrap();
        let value = serde_json::to_value(&artifact).unwrap();
        let errors = validator
            .iter_errors(&value)
            .map(|error| format!("{}: {}", error.instance_path, error))
            .collect::<Vec<_>>();
        assert!(errors.is_empty(), "invalid duration preview: {errors:?}");
        let SelectionPreviewArtifact::FixedSourceExtension(preview) = artifact.selection_preview
        else {
            panic!("expected fixed-source duration preview");
        };
        assert_eq!(preview.added_track_count, 1);
        assert_eq!(preview.duration_result.unwrap().actual_ms, 240000);
        request["route"]["ordering_policy"] = Value::from("optimize_order");
        fs::write(&request_path, serde_json::to_vec(&request).unwrap()).unwrap();
        let optimized = analyze_bridge_request(&request_path).unwrap();
        let SelectionPreviewArtifact::FixedSourceExtension(optimized_preview) =
            optimized.selection_preview
        else {
            panic!("expected optimized fixed-source duration preview");
        };
        assert_eq!(optimized_preview.added_track_count, 1);
        assert_eq!(optimized_preview.duration_result.unwrap().actual_ms, 240000);
        request["route"]["ordering_policy"] = Value::from("preserve_order");
        let identity_path = directory.join("identities.json");
        let mut missing: Value =
            serde_json::from_slice(&fs::read(&identity_path).unwrap()).unwrap();
        for identity in missing["candidates"].as_array_mut().unwrap() {
            identity.as_object_mut().unwrap().remove("duration_ms");
        }
        let missing_bytes = serde_json::to_vec(&missing).unwrap();
        fs::write(&identity_path, &missing_bytes).unwrap();
        request["artifacts"]["candidate_identities"]["sha256"] =
            Value::from(format!("{:x}", Sha256::digest(&missing_bytes)));
        fs::write(&request_path, serde_json::to_vec(&request).unwrap()).unwrap();
        let missing_error = analyze_bridge_request(&request_path).unwrap_err();
        assert_eq!(missing_error.code, "DURATION_CANDIDATES_MISSING");
        request["extension"]["target_track_count"] = Value::from(2);
        request["extension"]["duration_target"] = serde_json::json!({
            "source_ms":120000,"minimum_ms":110000,"maximum_ms":130000
        });
        fs::write(&request_path, serde_json::to_vec(&request).unwrap()).unwrap();
        let within = analyze_bridge_request(&request_path).unwrap();
        let within_value = serde_json::to_value(&within).unwrap();
        let errors = validator
            .iter_errors(&within_value)
            .map(|error| format!("{}: {}", error.instance_path, error))
            .collect::<Vec<_>>();
        assert!(
            errors.is_empty(),
            "invalid no-addition duration preview: {errors:?}"
        );
        let SelectionPreviewArtifact::FixedSourceExtension(preview) = within.selection_preview
        else {
            panic!("expected fixed-source duration preview");
        };
        assert_eq!(preview.added_track_count, 0);
        assert_eq!(preview.duration_result.unwrap().actual_ms, 120000);
        request["extension"]["duration_target"]["source_ms"] = Value::from(140000);
        fs::write(&request_path, serde_json::to_vec(&request).unwrap()).unwrap();
        let too_long = analyze_bridge_request(&request_path).unwrap_err();
        assert_eq!(too_long.code, "DURATION_TARGET_INVALID");
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn duration_result_enforces_bounds_even_if_selection_is_wrong() {
        let target = DurationTargetRequest {
            source_ms: 200_000,
            minimum_ms: 300_000,
            maximum_ms: 330_000,
        };
        let durations = HashMap::from([(3, 60_000), (4, 40_000), (5, 31_000)]);
        let outcome = checked_duration_result(&target, &[3, 4], &durations).unwrap();
        assert_eq!(outcome.actual_ms, 300_000);
        assert!(checked_duration_result(&target, &[3], &durations).is_err());
        assert!(checked_duration_result(&target, &[3, 4, 5], &durations).is_err());
        assert!(checked_duration_result(&target, &[99], &durations).is_err());
    }

    #[test]
    fn fixed_source_extension_uses_duration_feasible_membership() {
        let tracks = (0..5)
            .map(|index| route::RouteTrack {
                features: [index as f32 / 100.0; 23],
                artist_key: format!("artist-{index}"),
                artist_repeat_keys: Vec::new(),
                album_key: format!("album-{index}"),
            })
            .collect::<Vec<_>>();
        let config = route::SearchConfig {
            seed_limit: 2,
            learned_percent: 0,
            deterministic_seed: 1,
            restart_count: 0,
            artist_window: 0,
            album_window: 0,
        };
        let durations = HashMap::from([(2, 110_000), (3, 60_000), (4, 40_000)]);
        let mut progress = ProgressReporter::disabled();
        let result = select_fixed_source_extension(
            3,
            Some(5),
            &[0, 1],
            &[0, 1],
            &[2, 3, 4],
            true,
            FixedSourceExtensionContext {
                tracks: &tracks,
                learned_matrix: &Array2::eye(23),
                route_config: &config,
                selection: SelectionSettings::default(),
                shortlist_limit: 256,
                guidance: None,
                duration_goal: Some(DurationGoal {
                    minimum_added_ms: 100_000,
                    maximum_added_ms: 100_000,
                    candidate_durations: &durations,
                }),
                progress: &mut progress,
            },
        )
        .unwrap();
        assert_eq!(
            result
                .additions
                .iter()
                .map(|addition| addition.candidate)
                .collect::<Vec<_>>(),
            vec![3, 4]
        );
        assert!(route::repeat_violations(&result.final_route, &tracks, &config).is_empty());
    }

    #[test]
    fn duration_extension_tries_another_membership_after_repeat_conflict() {
        let tracks = ["a", "a", "a", "b"]
            .iter()
            .enumerate()
            .map(|(index, artist)| route::RouteTrack {
                features: [index as f32 / 100.0; 23],
                artist_key: (*artist).to_owned(),
                artist_repeat_keys: Vec::new(),
                album_key: format!("album-{index}"),
            })
            .collect::<Vec<_>>();
        let config = route::SearchConfig {
            seed_limit: 2,
            learned_percent: 0,
            deterministic_seed: 1,
            restart_count: 0,
            artist_window: 1,
            album_window: 0,
        };
        let durations = HashMap::from([(2, 60_000), (3, 60_000)]);
        let mut progress = ProgressReporter::disabled();
        let result = select_fixed_source_extension(
            3,
            Some(4),
            &[0, 1],
            &[0, 1],
            &[2, 3],
            true,
            FixedSourceExtensionContext {
                tracks: &tracks,
                learned_matrix: &Array2::eye(23),
                route_config: &config,
                selection: SelectionSettings::default(),
                shortlist_limit: 256,
                guidance: None,
                duration_goal: Some(DurationGoal {
                    minimum_added_ms: 60_000,
                    maximum_added_ms: 60_000,
                    candidate_durations: &durations,
                }),
                progress: &mut progress,
            },
        )
        .unwrap();
        assert_eq!(result.additions[0].candidate, 3);
        assert!(route::repeat_violations(&result.final_route, &tracks, &config).is_empty());
    }

    #[test]
    fn duration_extension_does_not_spend_its_membership_budget_on_impossible_repeats() {
        let tracks = (0..133)
            .map(|index| route::RouteTrack {
                features: [index as f32 / 10000.0; 23],
                artist_key: if index == 132 { "b" } else { "a" }.to_owned(),
                artist_repeat_keys: Vec::new(),
                album_key: format!("album-{index}"),
            })
            .collect::<Vec<_>>();
        let config = route::SearchConfig {
            seed_limit: 2,
            learned_percent: 0,
            deterministic_seed: 1,
            restart_count: 0,
            artist_window: 1,
            album_window: 0,
        };
        let candidates = (2..133).collect::<Vec<_>>();
        let durations = candidates
            .iter()
            .map(|id| (*id, 60_000))
            .collect::<HashMap<_, _>>();
        let mut progress = ProgressReporter::disabled();
        let result = select_fixed_source_extension(
            3,
            Some(3),
            &[0, 1],
            &[0, 1],
            &candidates,
            true,
            FixedSourceExtensionContext {
                tracks: &tracks,
                learned_matrix: &Array2::eye(23),
                route_config: &config,
                selection: SelectionSettings::default(),
                shortlist_limit: 256,
                guidance: None,
                duration_goal: Some(DurationGoal {
                    minimum_added_ms: 60_000,
                    maximum_added_ms: 60_000,
                    candidate_durations: &durations,
                }),
                progress: &mut progress,
            },
        )
        .unwrap();
        assert_eq!(result.additions[0].candidate, 132);
    }

    #[test]
    fn duration_extension_can_keep_the_source_without_additions() {
        let tracks = (0..2)
            .map(|index| route::RouteTrack {
                features: [index as f32 / 100.0; 23],
                artist_key: format!("artist-{index}"),
                artist_repeat_keys: Vec::new(),
                album_key: format!("album-{index}"),
            })
            .collect::<Vec<_>>();
        let config = route::SearchConfig {
            seed_limit: 2,
            learned_percent: 0,
            deterministic_seed: 1,
            restart_count: 0,
            artist_window: 0,
            album_window: 0,
        };
        let durations = HashMap::new();
        let mut progress = ProgressReporter::disabled();
        let result = select_fixed_source_extension(
            2,
            Some(2),
            &[0, 1],
            &[0, 1],
            &[],
            true,
            FixedSourceExtensionContext {
                tracks: &tracks,
                learned_matrix: &Array2::eye(23),
                route_config: &config,
                selection: SelectionSettings::default(),
                shortlist_limit: 256,
                guidance: None,
                duration_goal: Some(DurationGoal {
                    minimum_added_ms: 0,
                    maximum_added_ms: 60_000,
                    candidate_durations: &durations,
                }),
                progress: &mut progress,
            },
        )
        .unwrap();
        assert!(result.additions.is_empty());
        assert_eq!(result.final_route, vec![0, 1]);
    }

    #[test]
    fn fixed_source_extension_reaches_exact_target_without_relevance_drift() {
        let tracks = (0..32)
            .map(|index| route::RouteTrack {
                features: std::array::from_fn(|feature| {
                    index as f32 / 100.0 + feature as f32 / 1000.0
                }),
                artist_key: format!("artist-{index}"),
                artist_repeat_keys: Vec::new(),
                album_key: format!("album-{index}"),
            })
            .collect::<Vec<_>>();
        let config = route::SearchConfig {
            seed_limit: 3,
            learned_percent: 20,
            deterministic_seed: 20260721,
            restart_count: 0,
            artist_window: 5,
            album_window: 10,
        };
        let candidates = (2..tracks.len()).collect::<Vec<_>>();
        let mut progress = ProgressReporter::disabled();
        let extension_result = select_fixed_source_extension(
            25,
            None,
            &[0, 1],
            &[0, 1],
            &candidates,
            false,
            FixedSourceExtensionContext {
                tracks: &tracks,
                learned_matrix: &Array2::eye(23),
                route_config: &config,
                selection: SelectionSettings::default(),
                shortlist_limit: 256,
                guidance: None,
                duration_goal: None,
                progress: &mut progress,
            },
        )
        .unwrap();
        assert_eq!(extension_result.final_route.len(), 25);
        assert_eq!(extension_result.additions.len(), 23);
        assert_eq!(
            extension_result
                .final_route
                .iter()
                .collect::<HashSet<_>>()
                .len(),
            25
        );
        assert_eq!(
            extension_result
                .final_route
                .iter()
                .filter(|index| **index == 0 || **index == 1)
                .copied()
                .collect::<Vec<_>>(),
            vec![0, 1]
        );
        assert!(
            route::repeat_violations(&extension_result.final_route, &tracks, &config).is_empty()
        );

        let mut progress = ProgressReporter::disabled();
        let preserved = select_fixed_source_extension(
            25,
            None,
            &[0, 1],
            &[1, 0],
            &candidates,
            true,
            FixedSourceExtensionContext {
                tracks: &tracks,
                learned_matrix: &Array2::eye(23),
                route_config: &config,
                selection: SelectionSettings::default(),
                shortlist_limit: 256,
                guidance: None,
                duration_goal: None,
                progress: &mut progress,
            },
        )
        .unwrap();
        assert_eq!(
            preserved.selected_strategy,
            "fixed-source-extension-preserve-order"
        );
        assert_eq!(preserved.final_route.len(), 25);
        assert_eq!(
            preserved
                .final_route
                .iter()
                .filter(|index| **index == 0 || **index == 1)
                .copied()
                .collect::<Vec<_>>(),
            vec![1, 0]
        );
        assert!(route::repeat_violations(&preserved.final_route, &tracks, &config).is_empty());

        let varied = |seed| {
            let mut progress = ProgressReporter::disabled();
            select_fixed_source_extension(
                25,
                None,
                &[0, 1],
                &[0, 1],
                &candidates,
                false,
                FixedSourceExtensionContext {
                    tracks: &tracks,
                    learned_matrix: &Array2::eye(23),
                    route_config: &config,
                    selection: SelectionSettings {
                        variation_percent: 100,
                        generation_seed: seed,
                    },
                    guidance: None,
                    duration_goal: None,
                    shortlist_limit: 256,
                    progress: &mut progress,
                },
            )
            .unwrap()
            .additions
        };
        assert_eq!(varied(101), varied(101));
        assert_ne!(
            varied(101)
                .iter()
                .map(|entry| entry.candidate)
                .collect::<HashSet<_>>(),
            varied(202)
                .iter()
                .map(|entry| entry.candidate)
                .collect::<HashSet<_>>()
        );
    }

    #[test]
    fn fixed_source_lastfm_target_expands_the_bliss_pool_until_supported_candidates_are_reachable()
    {
        let weights = guidance::GuidanceWeights::from_policy(&[GuidancePolicyEntry {
            provider_id: "lastfm-guidance".to_owned(),
            channel: "lastfm_artist".to_owned(),
            weight: 1.0,
            target_percent: Some(75),
        }]);
        let candidates = (0..3_000).collect::<Vec<_>>();
        let contributions = (500..527)
            .map(|candidate| {
                (
                    candidate,
                    vec![guidance::AppliedGuidanceContribution {
                        explanations: Vec::new(),
                        provider_id: "lastfm-guidance".to_owned(),
                        channel: "lastfm_artist".to_owned(),
                        scope: bliss_playlist_guidance_spi::GuidanceScope::Global,
                        signal_score: 1.0,
                        confidence: 1.0,
                        policy_weight: 1.0,
                        contribution: 1.0,
                        rationale: None,
                    }],
                )
            })
            .collect::<BTreeMap<_, _>>();

        let plan =
            fixed_source_guidance_pool_plan(35, 256, 0, &weights, &candidates, &contributions);

        assert_eq!(plan.baseline_limit, 350);
        assert_eq!(plan.provider_scored_limit, 2_560);
        assert_eq!(plan.selection_limit, 527);
        assert!(plan.expanded_for_target_support);
    }

    #[test]
    fn variation_target_share_keeps_a_deep_lastfm_supported_candidate_selectable() {
        // This mirrors the Pi failure: the eligible Bliss-ranked pool had
        // 2,560 tracks, but the available Last.fm evidence first appeared
        // hundreds of places below the acoustic top. A DSTM-style target
        // multiplier must still make that candidate competitive when
        // Variation is enabled; absolute-rank exponential decay reduced its
        // weight to virtually zero.
        let supported = fixed_source_variation_candidate_weight(500, 2_560, 460.0, 0.0);
        let top_bliss_only = fixed_source_variation_candidate_weight(0, 2_560, 1.0, 0.0);

        assert!(
            supported > top_bliss_only,
            "target support must remain selectable inside the expanded Bliss pool"
        );
    }

    #[test]
    fn decoded_library_cache_is_identity_bound_and_round_trips() {
        let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
        let original = std::env::current_dir().unwrap();
        std::env::set_current_dir(repository).unwrap();
        let mut request = decode_request(Path::new(
            "fixtures/synthetic/automatic-bridge-request.json",
        ))
        .unwrap();
        request.artifacts.database.cache_identity = Some("fixture-identity-v1".to_owned());
        let database = BlissDatabase::open_read_only(&request.artifacts.database.path).unwrap();
        let library = load_usable_library(&database).unwrap();
        let database_sha256 = hash_artifact(&request.artifacts.database, "database").unwrap();
        let cache_dir = std::env::temp_dir().join(format!(
            "bliss-playlist-optimizer-cache-test-{}",
            std::process::id()
        ));
        let cache = LibraryCache {
            format_version: LIBRARY_CACHE_VERSION,
            database_path: request.artifacts.database.path.clone(),
            database_identity: request.artifacts.database.cache_identity.clone().unwrap(),
            database_sha256: database_sha256.clone(),
            library: library.clone(),
        };
        store_library_cache(&cache_dir, &request.artifacts.database, &cache);
        let loaded = load_library_cache(&cache_dir, &request.artifacts.database).unwrap();
        assert_eq!(loaded.database_sha256, database_sha256);
        assert_eq!(loaded.library.len(), library.len());
        assert_eq!(loaded.library.metadata(0).file, library.metadata(0).file);

        let mut inconsistent = cache.clone();
        inconsistent.library.tracks.pop();
        store_library_cache(&cache_dir, &request.artifacts.database, &inconsistent);
        assert!(load_library_cache(&cache_dir, &request.artifacts.database).is_none());
        store_library_cache(&cache_dir, &request.artifacts.database, &cache);

        let cache_path = library_cache_path(&cache_dir, &request.artifacts.database.path);
        let mut corrupted = fs::read(&cache_path).unwrap();
        let last = corrupted.last_mut().unwrap();
        *last ^= 0x01;
        fs::write(&cache_path, corrupted).unwrap();
        assert!(load_library_cache(&cache_dir, &request.artifacts.database).is_none());

        store_library_cache(&cache_dir, &request.artifacts.database, &cache);
        request.artifacts.database.cache_identity = Some("changed".to_owned());
        assert!(load_library_cache(&cache_dir, &request.artifacts.database).is_none());
        let _ = fs::remove_dir_all(cache_dir);
        std::env::set_current_dir(original).unwrap();
    }

    #[test]
    fn local_candidate_inventory_is_hash_and_database_bound() {
        let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
        let original = std::env::current_dir().unwrap();
        std::env::set_current_dir(repository).unwrap();
        let temporary_root = std::env::temp_dir().join(format!(
            "bliss-playlist-optimizer-inventory-test-{}",
            std::process::id()
        ));
        fs::create_dir_all(&temporary_root).unwrap();
        let mut request = decode_request(Path::new(
            "fixtures/synthetic/automatic-bridge-request.json",
        ))
        .unwrap();
        request.artifacts.database.cache_identity = Some("inventory-fixture-v1".to_owned());
        let database = BlissDatabase::open_read_only(&request.artifacts.database.path).unwrap();
        let library = load_usable_library(&database).unwrap();
        let allowed = vec![library.metadata(0).row_id, library.metadata(1).row_id];
        let inventory_path = temporary_root.join("inventory.json");
        let inventory = serde_json::json!({
            "schema_version": 1,
            "schema_identity": "lms-local-candidate-inventory-v1",
            "generated_at": 1,
            "database_cache_identity": "inventory-fixture-v1",
            "lms_scan_time": 1,
            "lms_local_track_count": 2,
            "usable_bliss_row_count": library.len(),
            "allowed_row_ids": allowed,
        });
        let bytes = serde_json::to_vec(&inventory).unwrap();
        fs::write(&inventory_path, &bytes).unwrap();
        let artifact = Artifact {
            path: inventory_path.to_string_lossy().into_owned(),
            sha256: Some(format!("{:x}", Sha256::digest(&bytes))),
            schema_identity: Some("lms-local-candidate-inventory-v1".to_owned()),
            cache_identity: None,
        };

        let (rows, _) =
            load_local_candidate_inventory(&artifact, &request.artifacts.database, &library, true)
                .unwrap();
        assert_eq!(rows.len(), 2);
        assert!(rows.contains(&library.metadata(0).row_id));

        request.artifacts.database.cache_identity = Some("changed".to_owned());
        let failure =
            load_local_candidate_inventory(&artifact, &request.artifacts.database, &library, true)
                .unwrap_err();
        assert_eq!(failure.code, "CANDIDATE_INVENTORY_DATABASE_MISMATCH");

        let _ = fs::remove_dir_all(temporary_root);
        std::env::set_current_dir(original).unwrap();
    }

    #[test]
    fn candidate_identity_inventory_is_hash_bound_and_limited_to_allowed_rows() {
        let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
        let original = std::env::current_dir().unwrap();
        std::env::set_current_dir(repository).unwrap();
        let temporary_root = std::env::temp_dir().join(format!(
            "bliss-playlist-optimizer-identities-test-{}",
            std::process::id()
        ));
        fs::create_dir_all(&temporary_root).unwrap();
        let mut request = decode_request(Path::new(
            "fixtures/synthetic/automatic-bridge-request.json",
        ))
        .unwrap();
        request.artifacts.database.cache_identity = Some("identities-fixture-v1".to_owned());
        let database = BlissDatabase::open_read_only(&request.artifacts.database.path).unwrap();
        let library = load_usable_library(&database).unwrap();
        let allowed_rows = HashSet::from([library.metadata(0).row_id]);
        let path = temporary_root.join("identities.json");
        let payload = serde_json::json!({
            "schema_version": 1,
            "schema_identity": "eligible-candidate-identities-v1",
            "database_cache_identity": "identities-fixture-v1",
            "candidates": [{
                "candidate_id": format!("bliss-row-{}", library.metadata(0).row_id),
                "row_id": library.metadata(0).row_id,
                "lms_urlmd5": "url-0",
                "title": "Candidate title",
                "artist": "Candidate artist",
                "duration_ms": 234567,
                "album": "Candidate album",
                "recording_mbid": "11111111-1111-1111-1111-111111111111",
                "artist_mbid": "22222222-2222-2222-2222-222222222222"
            }]
        });
        let bytes = serde_json::to_vec(&payload).unwrap();
        fs::write(&path, &bytes).unwrap();
        let artifact = Artifact {
            path: path.to_string_lossy().into_owned(),
            sha256: Some(format!("{:x}", Sha256::digest(&bytes))),
            schema_identity: Some("eligible-candidate-identities-v1".to_owned()),
            cache_identity: None,
        };

        let (identities, _) = load_candidate_identities(
            &artifact,
            &request.artifacts.database,
            &library,
            &allowed_rows,
        )
        .unwrap();
        assert_eq!(identities.get(&0).unwrap().duration_ms, Some(234567));
        let provider_candidate = provider_candidate(0, &library, &identities);
        let anchor = inserted_anchor_semantic_identity(0, &library, &identities);
        assert_eq!(
            anchor.recording_mbid.as_deref(),
            Some("11111111-1111-1111-1111-111111111111")
        );
        assert!(anchor
            .artist_ids
            .contains(&"22222222-2222-2222-2222-222222222222".to_owned()));
        assert_eq!(
            anchor.title_name,
            semantic::normalize_identity("Candidate title")
        );
        assert_eq!(
            anchor.artist_name,
            semantic::normalize_identity("Candidate artist")
        );
        assert_eq!(provider_candidate.lms_urlmd5.as_deref(), Some("url-0"));
        assert_eq!(provider_candidate.title.as_deref(), Some("Candidate title"));
        assert_eq!(
            provider_candidate.artist.as_deref(),
            Some("Candidate artist")
        );
        assert_eq!(provider_candidate.album.as_deref(), Some("Candidate album"));
        assert_eq!(
            provider_candidate.recording_mbid.as_deref(),
            Some("11111111-1111-1111-1111-111111111111")
        );
        assert_eq!(
            provider_candidate.artist_mbids,
            vec!["22222222-2222-2222-2222-222222222222"]
        );
        assert_eq!(
            provider_candidate.database_file.as_deref(),
            Some(library.metadata(0).file.as_str())
        );

        let mut disallowed = payload;
        disallowed["candidates"][0]["row_id"] = serde_json::json!(library.metadata(1).row_id);
        disallowed["candidates"][0]["candidate_id"] =
            serde_json::json!(format!("bliss-row-{}", library.metadata(1).row_id));
        let disallowed_bytes = serde_json::to_vec(&disallowed).unwrap();
        fs::write(&path, &disallowed_bytes).unwrap();
        let failure = load_candidate_identities(
            &Artifact {
                sha256: Some(format!("{:x}", Sha256::digest(&disallowed_bytes))),
                ..artifact
            },
            &request.artifacts.database,
            &library,
            &allowed_rows,
        )
        .unwrap_err();
        assert_eq!(failure.code, "CANDIDATE_IDENTITIES_NONLOCAL_ROW");
        let _ = fs::remove_dir_all(temporary_root);
        std::env::set_current_dir(original).unwrap();
    }

    #[test]
    fn candidate_inventory_scopes_additions_without_rejecting_source_anchors() {
        let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
        let original = std::env::current_dir().unwrap();
        std::env::set_current_dir(repository).unwrap();
        let temporary_root = std::env::temp_dir().join(format!(
            "bliss-playlist-optimizer-inventory-filter-test-{}",
            std::process::id()
        ));
        fs::create_dir_all(&temporary_root).unwrap();
        let mut request: Value = serde_json::from_slice(
            &fs::read("fixtures/synthetic/preserve-automatic-request.json").unwrap(),
        )
        .unwrap();
        request["artifacts"]["database"]["cache_identity"] =
            Value::String("inventory-filter-fixture-v1".to_owned());
        let database_path = request["artifacts"]["database"]["path"].as_str().unwrap();
        let database = BlissDatabase::open_read_only(database_path).unwrap();
        let library = load_usable_library(&database).unwrap();
        // A candidate library is allowed to exclude every immutable source
        // anchor. The allowlist governs generated additions, not route input.
        let allowed = Vec::<u64>::new();
        let allowed_count = allowed.len();
        let inventory_path = temporary_root.join("inventory.json");
        let inventory = serde_json::json!({
            "schema_version": 1,
            "schema_identity": "lms-local-candidate-inventory-v1",
            "generated_at": 1,
            "database_cache_identity": "inventory-filter-fixture-v1",
            "lms_scan_time": 1,
            "lms_local_track_count": allowed_count,
            "usable_bliss_row_count": library.len(),
            "allowed_row_ids": allowed,
        });
        let inventory_bytes = serde_json::to_vec(&inventory).unwrap();
        fs::write(&inventory_path, &inventory_bytes).unwrap();
        request["artifacts"]["local_candidate_inventory"] = serde_json::json!({
            "path": inventory_path.to_string_lossy(),
            "sha256": format!("{:x}", Sha256::digest(&inventory_bytes)),
            "schema_identity": "lms-local-candidate-inventory-v1",
        });
        let request_path = temporary_root.join("request.json");
        fs::write(&request_path, serde_json::to_vec(&request).unwrap()).unwrap();

        let artifact = analyze_bridge_request(&request_path).unwrap();
        assert_eq!(artifact.local_candidate_track_count, Some(allowed_count));
        assert_eq!(artifact.eligible_candidate_count, 0);
        assert_eq!(
            artifact.non_local_candidate_excluded_count,
            Some(library.len() - allowed_count)
        );
        match artifact.selection_preview {
            SelectionPreviewArtifact::Automatic(preview) => {
                assert_eq!(preview.added_track_count, 0)
            }
            _ => {
                panic!("expected automatic preview")
            }
        }

        let _ = fs::remove_dir_all(temporary_root);
        std::env::set_current_dir(original).unwrap();
    }

    #[test]
    fn timed_bridge_request_reports_cold_miss_then_deterministic_warm_hit() {
        let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
        let original = std::env::current_dir().unwrap();
        std::env::set_current_dir(repository).unwrap();
        let temporary_root = std::env::temp_dir().join(format!(
            "bliss-playlist-optimizer-runtime-test-{}",
            std::process::id()
        ));
        let cache_dir = temporary_root.join("cache");
        fs::create_dir_all(&temporary_root).unwrap();
        let mut request: Value = serde_json::from_slice(
            &fs::read("fixtures/synthetic/automatic-bridge-request.json").unwrap(),
        )
        .unwrap();
        request["artifacts"]["database"]["cache_identity"] =
            Value::String("fixture-runtime-v1".to_owned());
        let request_path = temporary_root.join("request.json");
        fs::write(&request_path, serde_json::to_vec(&request).unwrap()).unwrap();
        let options = RuntimeOptions {
            timings: true,
            cache_dir: Some(cache_dir),
            progress_path: None,
            validate_contracts: true,
        };

        let mut cold = analyze_bridge_request_with_options(&request_path, &options).unwrap();
        let mut warm = analyze_bridge_request_with_options(&request_path, &options).unwrap();
        assert_eq!(cold.performance.as_ref().unwrap().database_cache, "miss");
        assert_eq!(warm.performance.as_ref().unwrap().database_cache, "hit");
        assert!(cold
            .performance
            .as_ref()
            .unwrap()
            .stages
            .iter()
            .any(|stage| stage.stage == "library_decode"));
        assert!(!warm
            .performance
            .as_ref()
            .unwrap()
            .stages
            .iter()
            .any(|stage| stage.stage == "library_decode"));
        cold.performance = None;
        warm.performance = None;
        assert_eq!(
            serde_json::to_string(&cold).unwrap(),
            serde_json::to_string(&warm).unwrap()
        );

        let _ = fs::remove_dir_all(temporary_root);
        std::env::set_current_dir(original).unwrap();
    }

    #[test]
    fn shortlisted_bridge_preview_matches_exhaustive_fixture_selection() {
        let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
        let original = std::env::current_dir().unwrap();
        std::env::set_current_dir(repository).unwrap();
        let temporary_root = std::env::temp_dir().join(format!(
            "bliss-playlist-optimizer-shortlist-test-{}",
            std::process::id()
        ));
        fs::create_dir_all(&temporary_root).unwrap();
        let source = Path::new("fixtures/synthetic/automatic-bridge-request.json");
        let exhaustive = analyze_bridge_request(source).unwrap();
        let mut request: Value = serde_json::from_slice(&fs::read(source).unwrap()).unwrap();
        request["extension"]["shortlist_limit"] = Value::from(5);
        let request_path = temporary_root.join("request.json");
        fs::write(&request_path, serde_json::to_vec(&request).unwrap()).unwrap();
        let shortlisted = analyze_bridge_request(&request_path).unwrap();

        let exhaustive_json = serde_json::to_value(&exhaustive).unwrap();
        let shortlisted_json = serde_json::to_value(&shortlisted).unwrap();
        assert_eq!(
            exhaustive_json["selection_preview"]["final_sequence"],
            shortlisted_json["selection_preview"]["final_sequence"]
        );
        assert_eq!(
            exhaustive_json["selection_preview"]["added_track_count"],
            shortlisted_json["selection_preview"]["added_track_count"]
        );
        assert_eq!(
            exhaustive.selected_route_objective,
            shortlisted.selected_route_objective
        );
        assert!(shortlisted.gaps.iter().all(|gap| {
            gap.shortlisted_candidate_count == Some(5)
                && gap.acoustic_shortlist_excluded_count == Some(1)
                && gap.evaluated_candidate_count == 5
        }));

        let _ = fs::remove_dir_all(temporary_root);
        std::env::set_current_dir(original).unwrap();
    }

    #[test]
    fn static_score_legs_report_static_strategy() {
        let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
        let source = repository.join("fixtures/synthetic/adaptive-scoring-request.json");
        let mut request: Value = serde_json::from_slice(&fs::read(source).unwrap()).unwrap();
        request["job_id"] = Value::String("static-score-label-test".to_owned());
        request["scoring"]["algorithm"] = Value::String("static".to_owned());
        let temporary = std::env::temp_dir().join(format!(
            "bliss-playlist-optimizer-static-score-{}.json",
            std::process::id()
        ));
        fs::write(&temporary, serde_json::to_vec_pretty(&request).unwrap()).unwrap();
        let artifact = score_request(&temporary).unwrap();
        let _ = fs::remove_file(temporary);

        assert_eq!(artifact.algorithm_requested, "static");
        assert_eq!(artifact.learned_percent, 100);
        assert!(artifact
            .legs
            .iter()
            .all(|leg| leg.algorithm == "static-weights"));
    }
    #[test]
    fn published_requests_validate_and_match_the_python_scoring_oracle() {
        let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
        let original = std::env::current_dir().unwrap();
        std::env::set_current_dir(repository).unwrap();

        let validation = validate_request(Path::new("examples/reorder-only-request.json"));
        let artifact = score_request(Path::new(
            "fixtures/synthetic/adaptive-scoring-request.json",
        ));
        let (
            route_artifact,
            bridge_artifact,
            semantic_bridge_artifact,
            preview_artifact,
            exact_artifact,
            infeasible_exact_artifact,
            preserve_automatic_artifact,
            preserve_exact_artifact,
            preserve_multi_track_artifact,
        ) = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| {
                (
                    optimize_route_request(Path::new(
                        "fixtures/synthetic/adaptive-scoring-request.json",
                    )),
                    analyze_bridge_request(Path::new(
                        "fixtures/synthetic/automatic-bridge-request.json",
                    )),
                    analyze_bridge_request(Path::new(
                        "fixtures/synthetic/semantic-bridge-request.json",
                    )),
                    analyze_bridge_request(Path::new(
                        "fixtures/synthetic/automatic-preview-request.json",
                    )),
                    analyze_bridge_request(Path::new(
                        "fixtures/synthetic/exact-count-request.json",
                    )),
                    analyze_bridge_request(Path::new(
                        "fixtures/synthetic/exact-count-infeasible-request.json",
                    )),
                    analyze_bridge_request(Path::new(
                        "fixtures/synthetic/preserve-automatic-request.json",
                    )),
                    analyze_bridge_request(Path::new(
                        "fixtures/synthetic/preserve-exact-count-request.json",
                    )),
                    analyze_bridge_request(Path::new(
                        "fixtures/synthetic/preserve-multi-track-gap-request.json",
                    )),
                )
            });
        let (
            exact_one_worker,
            infeasible_exact_one_worker,
            preserve_automatic_one_worker,
            preserve_exact_one_worker,
            preserve_multi_track_one_worker,
        ) = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| {
                (
                    analyze_bridge_request(Path::new(
                        "fixtures/synthetic/exact-count-request.json",
                    )),
                    analyze_bridge_request(Path::new(
                        "fixtures/synthetic/exact-count-infeasible-request.json",
                    )),
                    analyze_bridge_request(Path::new(
                        "fixtures/synthetic/preserve-automatic-request.json",
                    )),
                    analyze_bridge_request(Path::new(
                        "fixtures/synthetic/preserve-exact-count-request.json",
                    )),
                    analyze_bridge_request(Path::new(
                        "fixtures/synthetic/preserve-multi-track-gap-request.json",
                    )),
                )
            });

        let conflict_path = Path::new("fixtures/synthetic/preserve-automatic-request.json");
        let mut conflict_timings = StageTimings::default();
        let mut conflict_progress = ProgressReporter::disabled();
        let mut conflict = prepare_runtime_request(
            conflict_path,
            &RuntimeOptions::disabled(),
            &mut conflict_timings,
            &mut conflict_progress,
        )
        .unwrap();
        let mut conflict_request = conflict.request;
        let first_artist = conflict_request.source_tracks[0].artist.clone();
        let first_artist_identity_keys = vec!["artist-mbid:repeat-conflict".to_owned()];
        let first_primary_artist_identity_key = Some("artist-mbid:repeat-conflict".to_owned());
        conflict_request.source_tracks[0].artist_identity_keys = first_artist_identity_keys.clone();
        conflict_request.source_tracks[0].primary_artist_identity_key =
            first_primary_artist_identity_key.clone();
        conflict_request.source_tracks[1].artist = first_artist;
        conflict_request.source_tracks[1].artist_identity_keys = first_artist_identity_keys;
        conflict_request.source_tracks[1].primary_artist_identity_key =
            first_primary_artist_identity_key;
        let conflict_matrix_sha256 = conflict
            .summary
            .learned_matrix_sha256
            .clone()
            .expect("synthetic fixture has a learned matrix");
        let conflict_learned_percent = conflict_request
            .scoring
            .adaptive
            .as_ref()
            .expect("synthetic fixture uses adaptive settings")
            .learned_percent;
        let preserve_repeat_conflict = analyze_bridge_validated(
            conflict.summary,
            conflict_request,
            conflict.semantic_bundle,
            conflict.learned_matrix.unwrap(),
            conflict_matrix_sha256,
            conflict_learned_percent,
            conflict.library.unwrap(),
            conflict.local_candidate_rows,
            conflict.candidate_identities,
            &mut conflict.guidance_host,
            &mut conflict_timings,
            &mut conflict_progress,
        )
        .unwrap_err();

        std::env::set_current_dir(original).unwrap();
        let summary = validation.unwrap();
        assert!(summary.valid);
        assert_eq!(summary.source_track_count, 2);
        assert_eq!(summary.database_schema, SUPPORTED_SCHEMA_IDENTITY);

        let artifact = artifact.unwrap();
        assert_eq!(artifact.source_track_ids.len(), 12);
        assert_eq!(artifact.legs.len(), 11);
        assert_eq!(artifact.parallel_execution, "rayon-indexed");
        let native_expected =
            include_str!("../fixtures/synthetic/expected-native-scoring-v1.json").trim();
        assert_eq!(serde_json::to_string(&artifact).unwrap(), native_expected);
        let expected: Value = serde_json::from_str(include_str!(
            "../fixtures/synthetic/expected-python-oracle-v1.json"
        ))
        .unwrap();
        let source = &expected["source_order_scoring"];
        for (actual, key) in [
            (artifact.objective, "objective"),
            (artifact.transition_sum, "transition_sum"),
            (artifact.worst_transition, "worst_transition"),
        ] {
            let expected = source[key].as_f64().unwrap();
            assert!(
                (actual - expected).abs() < 1e-5,
                "{key}: native={actual}, python={expected}"
            );
        }
        let route_artifact = route_artifact.unwrap();
        let route_expected =
            include_str!("../fixtures/synthetic/expected-native-route-v1.json").trim();
        assert_eq!(
            serde_json::to_string(&route_artifact).unwrap(),
            route_expected
        );
        assert_eq!(route_artifact.selected_strategy, "adaptive-arc");
        assert_eq!(
            route_artifact.selected_track_ids,
            (1..=12)
                .map(|index| format!("track-{index:02}"))
                .collect::<Vec<_>>()
        );
        let python_route = &expected;
        for (actual, key) in [
            (route_artifact.arc.objective, "objective"),
            (route_artifact.arc.transition_sum, "transition_sum"),
            (route_artifact.arc.worst_transition, "worst_transition"),
        ] {
            let expected = python_route[key].as_f64().unwrap();
            assert!(
                (actual - expected).abs() < 1e-5,
                "route {key}: native={actual}, python={expected}"
            );
        }

        let bridge_artifact = bridge_artifact.unwrap();
        let bridge_expected =
            include_str!("../fixtures/synthetic/expected-native-bridge-analysis-v1.json").trim();
        assert_eq!(
            serde_json::to_string(&bridge_artifact).unwrap(),
            bridge_expected
        );
        assert_eq!(bridge_artifact.usable_library_track_count, 18);
        assert_eq!(bridge_artifact.eligible_candidate_count, 6);
        assert_eq!(bridge_artifact.frozen_reference_count, 102);
        assert_eq!(bridge_artifact.gaps.len(), 11);
        assert!(bridge_artifact
            .gaps
            .iter()
            .all(|gap| gap.triggering == Some(false)));
        assert!(bridge_artifact
            .gaps
            .iter()
            .flat_map(|gap| &gap.accepted_candidates)
            .all(|candidate| candidate.candidate_id.starts_with("bliss-row-")));
        assert_eq!(bridge_artifact.semantic_mode, "bliss-only-empty-graph");
        assert!(bridge_artifact.provider_states.is_empty());
        assert!(bridge_artifact
            .gaps
            .iter()
            .all(|gap| gap.semantic_pool == semantic::SemanticPool::BlissOnly));

        let semantic_bridge_artifact = semantic_bridge_artifact.unwrap();
        let semantic_bridge_expected =
            include_str!("../fixtures/synthetic/expected-native-semantic-bridge-analysis-v1.json")
                .trim();
        assert_eq!(
            serde_json::to_string(&semantic_bridge_artifact).unwrap(),
            semantic_bridge_expected
        );
        assert_eq!(semantic_bridge_artifact.semantic_mode, "semantic-assisted");
        assert!(semantic_bridge_artifact
            .provider_states
            .iter()
            .any(|provider| provider.state == semantic::ProviderStatus::Failed));
        assert_eq!(
            semantic_bridge_artifact.gaps[8]
                .accepted_candidates
                .iter()
                .map(|candidate| candidate.semantic_tier)
                .collect::<Vec<_>>(),
            vec![
                semantic::SemanticTier::RecordingBoth,
                semantic::SemanticTier::ArtistLocal,
            ]
        );
        assert!(semantic_bridge_artifact.gaps[9]
            .accepted_candidates
            .iter()
            .any(|candidate| candidate.semantic_tier == semantic::SemanticTier::RecordingOne));
        assert_eq!(
            semantic_bridge_artifact.gaps[10].semantic_pool,
            semantic::SemanticPool::CollectionFallback
        );
        assert!(semantic_bridge_artifact.gaps[10]
            .accepted_candidates
            .iter()
            .any(|candidate| candidate.semantic_tier == semantic::SemanticTier::ArtistCollection));

        let preview_artifact = preview_artifact.unwrap();
        let preview_expected =
            include_str!("../fixtures/synthetic/expected-native-automatic-preview-v1.json").trim();
        assert_eq!(
            serde_json::to_string(&preview_artifact).unwrap(),
            preview_expected
        );
        let automatic = match &preview_artifact.selection_preview {
            SelectionPreviewArtifact::Automatic(automatic) => automatic,
            _ => {
                panic!("expected automatic preview")
            }
        };
        assert_eq!(automatic.max_added_tracks, 1);
        assert_eq!(automatic.added_track_count, 1);
        assert!(automatic.original_subsequence_preserved);
        assert!(automatic.unique_membership);
        assert_eq!(
            automatic
                .final_sequence
                .iter()
                .map(|entry| entry.track_id.as_str())
                .collect::<Vec<_>>(),
            vec![
                "track-01",
                "track-02",
                "bliss-row-3",
                "track-11",
                "track-12",
            ]
        );
        assert_eq!(
            automatic.decisions[1].reason,
            preview::DecisionReason::Selected
        );
        assert!(automatic.decisions[1].selected_bridge.is_some());

        let exact_artifact = exact_artifact.unwrap();
        let exact_expected =
            include_str!("../fixtures/synthetic/expected-native-exact-count-v1.json").trim();
        assert_eq!(
            serde_json::to_string(&exact_artifact).unwrap(),
            exact_expected
        );
        assert_eq!(
            serde_json::to_string(&exact_artifact).unwrap(),
            serde_json::to_string(&exact_one_worker.unwrap()).unwrap()
        );
        let exact = match &exact_artifact.selection_preview {
            SelectionPreviewArtifact::Exact(exact) => exact,
            _ => {
                panic!("expected exact-count preview")
            }
        };
        assert!(exact.feasible);
        assert_eq!(exact.requested_added_tracks, 2);
        assert_eq!(exact.added_track_count, 2);
        assert_eq!(
            exact
                .final_sequence
                .as_ref()
                .unwrap()
                .iter()
                .filter(|entry| entry.kind == "bridge")
                .count(),
            2
        );
        assert!(exact.infeasibility.is_none());

        let infeasible_exact_artifact = infeasible_exact_artifact.unwrap();
        let infeasible_expected =
            include_str!("../fixtures/synthetic/expected-native-exact-count-infeasible-v1.json")
                .trim();
        assert_eq!(
            serde_json::to_string(&infeasible_exact_artifact).unwrap(),
            infeasible_expected
        );
        assert_eq!(
            serde_json::to_string(&infeasible_exact_artifact).unwrap(),
            serde_json::to_string(&infeasible_exact_one_worker.unwrap()).unwrap()
        );
        let infeasible = match &infeasible_exact_artifact.selection_preview {
            SelectionPreviewArtifact::Exact(exact) => exact,
            _ => {
                panic!("expected exact-count preview")
            }
        };
        assert!(!infeasible.feasible);
        assert_eq!(infeasible.added_track_count, 0);
        assert!(infeasible.final_sequence.is_none());
        assert!(infeasible.decisions.is_empty());
        assert_eq!(
            infeasible
                .infeasibility
                .as_ref()
                .unwrap()
                .maximum_additions_found,
            3
        );
        assert_eq!(
            infeasible
                .infeasibility
                .as_ref()
                .unwrap()
                .structural_upper_bound,
            6
        );

        let preserve_automatic_artifact = preserve_automatic_artifact.unwrap();
        let preserve_automatic_expected =
            include_str!("../fixtures/synthetic/expected-native-preserve-automatic-v1.json").trim();
        assert_eq!(
            serde_json::to_string(&preserve_automatic_artifact).unwrap(),
            preserve_automatic_expected
        );
        assert_eq!(
            serde_json::to_string(&preserve_automatic_artifact).unwrap(),
            serde_json::to_string(&preserve_automatic_one_worker.unwrap()).unwrap()
        );
        assert_eq!(
            preserve_automatic_artifact.ordering_policy,
            "preserve_order"
        );
        assert_eq!(
            preserve_automatic_artifact.selected_strategy,
            "preserve-order"
        );
        assert_eq!(
            preserve_automatic_artifact.source_track_ids,
            preserve_automatic_artifact.selected_track_ids
        );
        let preserve_automatic = match &preserve_automatic_artifact.selection_preview {
            SelectionPreviewArtifact::Automatic(automatic) => automatic,
            _ => {
                panic!("expected automatic preview")
            }
        };
        assert_eq!(preserve_automatic.added_track_count, 1);
        assert_eq!(
            preserve_automatic
                .final_sequence
                .iter()
                .filter(|entry| entry.kind == "original")
                .map(|entry| entry.track_id.as_str())
                .collect::<Vec<_>>(),
            preserve_automatic_artifact
                .source_track_ids
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            preserve_automatic
                .final_sequence
                .iter()
                .filter(|entry| entry.kind == "bridge")
                .map(|entry| entry.track_id.as_str())
                .collect::<Vec<_>>(),
            vec!["bliss-row-5"]
        );

        let preserve_exact_artifact = preserve_exact_artifact.unwrap();
        let preserve_exact_expected =
            include_str!("../fixtures/synthetic/expected-native-preserve-exact-count-v1.json")
                .trim();
        assert_eq!(
            serde_json::to_string(&preserve_exact_artifact).unwrap(),
            preserve_exact_expected
        );
        assert_eq!(
            serde_json::to_string(&preserve_exact_artifact).unwrap(),
            serde_json::to_string(&preserve_exact_one_worker.unwrap()).unwrap()
        );
        assert_eq!(preserve_exact_artifact.ordering_policy, "preserve_order");
        assert_eq!(preserve_exact_artifact.selected_strategy, "preserve-order");
        assert_eq!(
            preserve_exact_artifact.source_track_ids,
            preserve_exact_artifact.selected_track_ids
        );
        let preserve_exact = match &preserve_exact_artifact.selection_preview {
            SelectionPreviewArtifact::Exact(exact) => exact,
            _ => {
                panic!("expected exact-count preview")
            }
        };
        assert!(preserve_exact.feasible);
        assert_eq!(preserve_exact.added_track_count, 2);
        let preserve_exact_sequence = preserve_exact.final_sequence.as_ref().unwrap();
        assert_eq!(
            preserve_exact_sequence
                .iter()
                .filter(|entry| entry.kind == "original")
                .map(|entry| entry.track_id.as_str())
                .collect::<Vec<_>>(),
            preserve_exact_artifact
                .source_track_ids
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            preserve_exact_sequence
                .iter()
                .filter(|entry| entry.kind == "bridge")
                .map(|entry| entry.track_id.as_str())
                .collect::<Vec<_>>(),
            vec!["bliss-row-5", "bliss-row-8"]
        );
        assert_eq!(
            preserve_repeat_conflict.code,
            "PRESERVED_ANCHOR_REPEAT_CONFLICT"
        );

        let preserve_multi_track_artifact = preserve_multi_track_artifact.unwrap();
        let preserve_multi_track_expected =
            include_str!("../fixtures/synthetic/expected-native-preserve-multi-track-gap-v1.json")
                .trim();
        assert_eq!(
            serde_json::to_string(&preserve_multi_track_artifact).unwrap(),
            preserve_multi_track_expected
        );
        assert_eq!(
            serde_json::to_string(&preserve_multi_track_artifact).unwrap(),
            serde_json::to_string(&preserve_multi_track_one_worker.unwrap()).unwrap()
        );
        assert_eq!(
            preserve_multi_track_artifact.source_track_ids,
            preserve_multi_track_artifact.selected_track_ids
        );
        let preserve_multi_track = match &preserve_multi_track_artifact.selection_preview {
            SelectionPreviewArtifact::Exact(exact) => exact,
            _ => {
                panic!("expected exact-count preview")
            }
        };
        assert!(preserve_multi_track.feasible);
        assert_eq!(preserve_multi_track.requested_added_tracks, 4);
        assert_eq!(preserve_multi_track.added_track_count, 4);
        assert_eq!(preserve_multi_track.search.max_tracks_per_gap, 2);
        assert!(
            preserve_multi_track.requested_added_tracks
                > preserve_multi_track_artifact.source_track_ids.len() - 1
        );
        let preserve_multi_track_sequence = preserve_multi_track.final_sequence.as_ref().unwrap();
        assert_eq!(
            preserve_multi_track_sequence
                .iter()
                .filter(|entry| entry.kind == "original")
                .map(|entry| entry.track_id.as_str())
                .collect::<Vec<_>>(),
            preserve_multi_track_artifact
                .source_track_ids
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            preserve_multi_track_sequence
                .iter()
                .filter(|entry| entry.kind == "bridge")
                .map(|entry| entry.track_id.as_str())
                .collect::<Vec<_>>(),
            vec!["bliss-row-3", "bliss-row-8", "bliss-row-7", "bliss-row-6"]
        );
        assert_eq!(
            preserve_multi_track
                .decisions
                .iter()
                .filter(|decision| decision.reason == preview::DecisionReason::Selected)
                .count(),
            4
        );
    }

    #[test]
    fn fixed_gap_fixture_is_contract_complete_and_worker_deterministic() {
        let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
        let original = std::env::current_dir().unwrap();
        std::env::set_current_dir(repository).unwrap();
        let path = Path::new("fixtures/synthetic/fixed-gap-count-request.json");
        let four = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| analyze_bridge_request(path))
            .unwrap();
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| analyze_bridge_request(path))
            .unwrap();
        std::env::set_current_dir(original).unwrap();

        assert_eq!(
            serde_json::to_string(&four).unwrap(),
            serde_json::to_string(&one).unwrap()
        );
        let fixed = match &four.selection_preview {
            SelectionPreviewArtifact::FixedGapCount(fixed) => fixed,
            _ => panic!("expected fixed-gap preview"),
        };
        assert_eq!(fixed.source_track_count, 4);
        assert_eq!(fixed.source_gap_count, 3);
        assert_eq!(fixed.tracks_per_gap, 2);
        assert_eq!(fixed.added_track_count, 6);
        assert!(fixed.no_endpoint_tracks);
        assert!(fixed.every_gap_exact_count);
        assert!(fixed.repeat_windows_satisfied);
        assert_eq!(fixed.final_sequence.len(), 10);
        assert_eq!(fixed.final_sequence.first().unwrap().kind, "original");
        assert_eq!(fixed.final_sequence.last().unwrap().kind, "original");
        for gap in 1..=fixed.source_gap_count {
            assert_eq!(
                fixed
                    .decisions
                    .iter()
                    .filter(|decision| {
                        decision.original_position == gap
                            && decision.reason == preview::DecisionReason::Selected
                    })
                    .count(),
                fixed.tracks_per_gap
            );
        }
    }

    #[test]
    fn route_result_reports_reaped_v3_snapshot_reader() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let source = root.join("fixtures/synthetic/adaptive-scoring-request.json");
        let mut request: Value = serde_json::from_slice(&fs::read(source).unwrap()).unwrap();
        let provider = root.join("fixtures/synthetic/guidance-v3-target-provider.py");
        let resource = serde_json::json!({"kind":"features","path":"/trusted/features.sqlite","access":"read_only",
            "consistency":{"kind":"snapshot","generation":"sha256:012345"}});
        request["guidance_addons"] = serde_json::json!([{"id":"one","program":"python",
            "args":[provider,"one"],"spi_version":3,"timeout_ms":5000,
            "options":{"expected_resource":resource},"resources_v3":[resource]}]);
        request["guidance_policy"] =
            serde_json::json!([{"provider_id":"one","channel":"track","weight":0.5}]);
        let path = std::env::temp_dir().join(format!(
            "optimizer-route-reader-{}.json",
            std::process::id()
        ));
        fs::write(&path, serde_json::to_vec(&request).unwrap()).unwrap();
        let result = optimize_route_request(&path).unwrap();
        fs::remove_file(path).unwrap();
        let result = serde_json::to_value(result).unwrap();
        assert_eq!(
            result["guidance_reader_lifecycle"],
            serde_json::json!([{"provider_id":"one","state":"reaped"}])
        );
        let schema: Value =
            serde_json::from_str(include_str!("../schemas/route-artifact-v1.schema.json")).unwrap();
        let validator = jsonschema::validator_for(&schema).unwrap();
        let errors = validator
            .iter_errors(&result)
            .map(|error| error.to_string())
            .collect::<Vec<_>>();
        assert!(
            errors.is_empty(),
            "actual v3 route result must satisfy its published schema: {errors:?}"
        );
    }

    #[test]
    fn bridge_result_reports_reaped_v3_snapshot_reader() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let source = root.join("fixtures/synthetic/fixed-gap-count-request.json");
        let mut request: Value = serde_json::from_slice(&fs::read(source).unwrap()).unwrap();
        let provider = root.join("fixtures/synthetic/guidance-v3-target-provider.py");
        let resource = serde_json::json!({"kind":"features","path":"/trusted/features.sqlite","access":"read_only",
            "consistency":{"kind":"snapshot","generation":"sha256:012345"}});
        request["guidance_addons"] = serde_json::json!([{"id":"one","program":"python",
            "args":[provider,"one"],"spi_version":3,"timeout_ms":5000,
            "options":{"expected_resource":resource},"resources_v3":[resource]}]);
        request["guidance_policy"] =
            serde_json::json!([{"provider_id":"one","channel":"track","weight":0.5}]);
        let path = std::env::temp_dir().join(format!(
            "optimizer-reader-result-{}.json",
            std::process::id()
        ));
        fs::write(&path, serde_json::to_vec(&request).unwrap()).unwrap();
        let result = analyze_bridge_request(&path).unwrap();
        let result = serde_json::to_value(result).unwrap();
        assert_eq!(
            result["guidance_reader_lifecycle"],
            serde_json::json!([{"provider_id":"one","state":"reaped"}])
        );
        let schema: Value = serde_json::from_str(include_str!(
            "../schemas/bridge-analysis-artifact-v1.schema.json"
        ))
        .unwrap();
        let validator = jsonschema::validator_for(&schema).unwrap();
        let errors = validator
            .iter_errors(&result)
            .map(|error| error.to_string())
            .collect::<Vec<_>>();
        assert!(
            errors.is_empty(),
            "actual v3 bridge result must satisfy its published schema: {errors:?}"
        );
        // A failed spawn proves absence only if the configured ID is unique.
        let valid_addon = request["guidance_addons"][0].clone();
        request["guidance_addons"][0]["program"] =
            serde_json::json!("provider-that-does-not-exist");
        fs::write(&path, serde_json::to_vec(&request).unwrap()).unwrap();
        let result = serde_json::to_value(analyze_bridge_request(&path).unwrap()).unwrap();
        assert_eq!(
            result["guidance_reader_lifecycle"],
            serde_json::json!([{"provider_id":"one","state":"not_started"}])
        );
        assert!(validator.is_valid(&result));
        request["guidance_addons"] =
            serde_json::json!([valid_addon, request["guidance_addons"][0]]);
        fs::write(&path, serde_json::to_vec(&request).unwrap()).unwrap();
        let result = serde_json::to_value(analyze_bridge_request(&path).unwrap()).unwrap();
        assert!(result.get("guidance_reader_lifecycle").is_none());
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn optimized_fixed_gap_can_separate_original_repeat_with_a_bridge() {
        let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
        let original = std::env::current_dir().unwrap();
        std::env::set_current_dir(repository).unwrap();
        let source = repository.join("fixtures/synthetic/fixed-gap-count-request.json");
        let mut value: Value = serde_json::from_slice(&fs::read(source).unwrap()).unwrap();
        value["source_tracks"].as_array_mut().unwrap().truncate(2);
        for i in 0..2 {
            value["source_tracks"][i]["artist_identity_keys"] =
                serde_json::json!(["artist-mbid:same"]);
            value["source_tracks"][i]["primary_artist_identity_key"] =
                serde_json::json!("artist-mbid:same");
        }
        value["route"]["ordering_policy"] = serde_json::json!("optimize_order");
        value["route"]["search"]["restart_count"] = serde_json::json!(1);
        value["repeat_windows"] = serde_json::json!({"artist":1,"album":0,"track":0});
        value["extension"]["tracks_per_gap"] = serde_json::json!(1);
        let path = std::env::temp_dir().join(format!(
            "bcb-optimized-fixed-gap-{}.json",
            std::process::id()
        ));
        fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let result = analyze_bridge_request(&path);
        let _ = fs::remove_file(path);
        std::env::set_current_dir(original).unwrap();
        assert!(
            result.is_ok(),
            "a bridge can separate same-artist source anchors: {:?}",
            result.err().map(|error| error.message)
        );
    }

    #[test]
    fn fixed_gap_source_repeat_conflict_fails_before_search() {
        let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
        let original = std::env::current_dir().unwrap();
        std::env::set_current_dir(repository).unwrap();
        let source = repository.join("fixtures/synthetic/fixed-gap-count-request.json");
        let mut request: Value = serde_json::from_slice(&fs::read(source).unwrap()).unwrap();
        request["repeat_windows"]["artist"] = Value::from(3);
        request["source_tracks"][1]["artist"] = request["source_tracks"][0]["artist"].clone();
        request["source_tracks"][0]["artist_identity_keys"] =
            serde_json::json!(["artist-mbid:repeat-conflict"]);
        request["source_tracks"][0]["primary_artist_identity_key"] =
            Value::from("artist-mbid:repeat-conflict");
        request["source_tracks"][1]["artist_identity_keys"] =
            serde_json::json!(["artist-mbid:repeat-conflict"]);
        request["source_tracks"][1]["primary_artist_identity_key"] =
            Value::from("artist-mbid:repeat-conflict");
        request["artifacts"]["database"]["path"] =
            Value::from("fixtures/synthetic/does-not-exist.db");
        let temporary = std::env::temp_dir().join(format!(
            "bliss-playlist-optimizer-fixed-gap-repeat-{}.json",
            std::process::id()
        ));
        fs::write(&temporary, serde_json::to_vec_pretty(&request).unwrap()).unwrap();
        let failure = analyze_bridge_request(&temporary).unwrap_err();
        let _ = fs::remove_file(temporary);
        std::env::set_current_dir(original).unwrap();

        assert_eq!(failure.code, "FIXED_GAP_SOURCE_REPEAT_CONFLICT");
    }

    #[test]
    fn repeat_window_repair_fixture_is_minimal_and_worker_deterministic() {
        let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
        let original = std::env::current_dir().unwrap();
        std::env::set_current_dir(repository).unwrap();
        let source = repository.join("fixtures/synthetic/fixed-gap-count-request.json");
        let mut request: Value = serde_json::from_slice(&fs::read(source).unwrap()).unwrap();
        request["extension"] = serde_json::json!({
            "mode": "repeat_window_repair",
            "max_added_tracks": 2,
            "candidate_limit": 16,
            "shortlist_limit": 256,
            "gap_context_mode": "rolling"
        });
        request["repeat_windows"]["artist"] = Value::from(2);
        request["source_tracks"][1]["artist"] = request["source_tracks"][0]["artist"].clone();
        request["source_tracks"][0]["artist_identity_keys"] =
            serde_json::json!(["artist-mbid:repeat-conflict"]);
        request["source_tracks"][0]["primary_artist_identity_key"] =
            Value::from("artist-mbid:repeat-conflict");
        request["source_tracks"][1]["artist_identity_keys"] =
            serde_json::json!(["artist-mbid:repeat-conflict"]);
        request["source_tracks"][1]["primary_artist_identity_key"] =
            Value::from("artist-mbid:repeat-conflict");
        let temporary = std::env::temp_dir().join(format!(
            "bliss-playlist-optimizer-repeat-window-repair-{}.json",
            std::process::id()
        ));
        fs::write(&temporary, serde_json::to_vec_pretty(&request).unwrap()).unwrap();
        let four = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| analyze_bridge_request(&temporary));
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| analyze_bridge_request(&temporary));
        let _ = fs::remove_file(temporary);
        std::env::set_current_dir(original).unwrap();

        let four = four.unwrap();
        let one = one.unwrap();
        assert_eq!(
            serde_json::to_string(&four).unwrap(),
            serde_json::to_string(&one).unwrap()
        );
        let repair = match &four.selection_preview {
            SelectionPreviewArtifact::RepeatWindowRepair(repair) => repair,
            _ => panic!("expected repeat-window repair preview"),
        };
        assert_eq!(repair.source_track_count, 4);
        assert_eq!(repair.source_gap_count, 3);
        assert_eq!(repair.added_track_count, 2);
        assert!(repair.no_endpoint_tracks);
        assert!(repair.repeat_windows_satisfied);
        assert!(repair.minimum_total_selected);
        assert_eq!(repair.final_sequence.len(), 6);
    }

    #[test]
    fn optimized_repeat_window_repair_routes_sources_before_adding_spacing() {
        let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
        let original = std::env::current_dir().unwrap();
        std::env::set_current_dir(repository).unwrap();
        let source = repository.join("fixtures/synthetic/fixed-gap-count-request.json");
        let mut request: Value = serde_json::from_slice(&fs::read(source).unwrap()).unwrap();
        request["route"]["ordering_policy"] = Value::from("optimize_order");
        request["extension"] = serde_json::json!({
            "mode": "repeat_window_repair",
            "max_added_tracks": 4,
            "candidate_limit": 16,
            "shortlist_limit": 256,
            "gap_context_mode": "rolling"
        });
        request["repeat_windows"]["artist"] = Value::from(4);
        request["source_tracks"][1]["artist"] = request["source_tracks"][0]["artist"].clone();
        request["source_tracks"][0]["artist_identity_keys"] =
            serde_json::json!(["artist-mbid:repeat-conflict"]);
        request["source_tracks"][0]["primary_artist_identity_key"] =
            Value::from("artist-mbid:repeat-conflict");
        request["source_tracks"][1]["artist_identity_keys"] =
            serde_json::json!(["artist-mbid:repeat-conflict"]);
        request["source_tracks"][1]["primary_artist_identity_key"] =
            Value::from("artist-mbid:repeat-conflict");
        let temporary = std::env::temp_dir().join(format!(
            "bliss-playlist-optimizer-optimized-repeat-repair-{}.json",
            std::process::id()
        ));
        fs::write(&temporary, serde_json::to_vec_pretty(&request).unwrap()).unwrap();
        let result = analyze_bridge_request(&temporary);
        let _ = fs::remove_file(temporary);
        std::env::set_current_dir(original).unwrap();

        let artifact = result.unwrap();
        let repair = match artifact.selection_preview {
            SelectionPreviewArtifact::RepeatWindowRepair(repair) => repair,
            _ => panic!("expected repeat-window repair preview"),
        };
        assert!(repair.added_track_count > 0);
        assert!(repair.repeat_windows_satisfied);
        assert!(repair.minimum_total_selected);
    }

    #[test]
    fn endpoint_slot_fixture_is_exact_and_worker_deterministic() {
        let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
        let original = std::env::current_dir().unwrap();
        std::env::set_current_dir(repository).unwrap();
        let path = Path::new("fixtures/synthetic/preserve-endpoint-slots-request.json");
        let four = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| analyze_bridge_request(path));
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| analyze_bridge_request(path));
        std::env::set_current_dir(original).unwrap();

        let artifact = four.unwrap();
        let expected =
            include_str!("../fixtures/synthetic/expected-native-preserve-endpoint-slots-v1.json")
                .trim();
        assert_eq!(serde_json::to_string(&artifact).unwrap(), expected);
        assert_eq!(
            serde_json::to_string(&artifact).unwrap(),
            serde_json::to_string(&one.unwrap()).unwrap()
        );

        let exact = match &artifact.selection_preview {
            SelectionPreviewArtifact::Exact(exact) => exact,
            _ => {
                panic!("expected exact-count preview")
            }
        };
        assert!(exact.feasible);
        assert_eq!(exact.requested_added_tracks, 4);
        assert_eq!(exact.added_track_count, 4);
        assert_eq!(exact.search.max_tracks_per_gap, 1);
        assert_eq!(exact.search.structural_upper_bound, 5);
        assert!(exact.requested_added_tracks > artifact.source_track_ids.len() - 1);
        let policy = exact.endpoint_policy.as_ref().unwrap();
        assert!(policy.opening_enabled);
        assert!(policy.closing_enabled);
        assert_eq!(policy.maximum_opening_tracks, 1);
        assert_eq!(policy.maximum_closing_tracks, 1);
        assert_eq!(exact.endpoint_decisions.len(), 2);
        assert_eq!(exact.endpoint_decisions[0].slot, "opening");
        assert_eq!(exact.endpoint_decisions[1].slot, "closing");
        assert!(exact
            .endpoint_decisions
            .iter()
            .all(|decision| decision.reason == preview::DecisionReason::Selected));

        let sequence = exact.final_sequence.as_ref().unwrap();
        assert_eq!(
            sequence
                .iter()
                .filter(|entry| entry.kind == "original")
                .map(|entry| entry.track_id.as_str())
                .collect::<Vec<_>>(),
            artifact
                .source_track_ids
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>()
        );
        assert_eq!(sequence.first().unwrap().kind, "bridge");
        assert_eq!(sequence.last().unwrap().kind, "bridge");
        assert_eq!(
            exact
                .decisions
                .iter()
                .filter(|decision| decision.reason == preview::DecisionReason::Selected)
                .map(|decision| decision.route_position)
                .collect::<Vec<_>>(),
            vec![3, 5]
        );
    }
}
