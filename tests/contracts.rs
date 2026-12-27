use serde_json::Value;
use std::path::{Path, PathBuf};

fn read_json(path: &Path) -> Value {
    let contents = std::fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", path.display()));
    serde_json::from_str(&contents)
        .unwrap_or_else(|error| panic!("invalid JSON in {}: {error}", path.display()))
}

fn repository_path(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(relative)
}

#[test]
fn guidance_contribution_schema_accepts_bounded_structured_explanations() {
    let root = read_json(&repository_path(
        "schemas/bridge-analysis-artifact-v1.schema.json",
    ));
    let schema = serde_json::json!({"$schema": root["$schema"], "$defs": root["$defs"],
        "$ref": "#/$defs/guidance_contribution"});
    let validator = jsonschema::validator_for(&schema).unwrap();
    let mut contribution = serde_json::json!({
        "provider_id":"example", "channel":"rating", "scope":"global", "signal_score":0.5,
        "confidence":1.0, "policy_weight":0.3, "contribution":0.15,
        "explanations":[{"message_key":"rating_match", "parameters":{"rating":4}}]
    });
    assert!(validator.is_valid(&contribution));
    contribution["explanations"][0]["parameters"]["rating"] = serde_json::json!({"unexpected":4});
    assert!(!validator.is_valid(&contribution));
}

#[test]
fn reader_lifecycle_schemas_reject_unproven_states() {
    for path in [
        "schemas/bridge-analysis-artifact-v1.schema.json",
        "schemas/route-artifact-v1.schema.json",
    ] {
        let root = read_json(&repository_path(path));
        let validator =
            jsonschema::validator_for(&root["properties"]["guidance_reader_lifecycle"]).unwrap();
        assert!(validator.is_valid(&serde_json::json!([{"provider_id":"one","state":"reaped"}])));
        assert!(
            validator.is_valid(&serde_json::json!([{"provider_id":"one","state":"not_started"}]))
        );
        assert!(
            validator.is_valid(&serde_json::json!([{"provider_id":"one","state":"unconfirmed"}]))
        );
        assert!(
            !validator.is_valid(&serde_json::json!([{"provider_id":"one","state":"timed_out"}]))
        );
        assert!(!validator
            .is_valid(&serde_json::json!([{"provider_id":"one","state":"reaped","extra":true}])));
    }
}

#[test]
fn optimizer_guidance_schema_preserves_v3_resource_consistency() {
    let root = read_json(&repository_path("schemas/optimizer-request-v1.schema.json"));
    let validator = jsonschema::validator_for(&root["properties"]["guidance_addons"]).unwrap();
    let mut addons = serde_json::json!([{"id":"example", "spi_version":3, "program":"provider", "resources_v3":[
        {"kind":"features","path":"/trusted/features", "access":"read_only", "consistency":{"kind":"snapshot","generation":"sha256:abc"}}
    ]}]);
    assert!(validator.is_valid(&addons));
    addons[0]["resources_v3"][0]["consistency"] = serde_json::json!({"kind":"snapshot"});
    assert!(!validator.is_valid(&addons));
}

fn assert_no_empty_object_keys(value: &Value, path: &str) {
    match value {
        Value::Object(object) => {
            assert!(!object.contains_key(""), "empty JSON key at {path}");
            for (key, child) in object {
                assert_no_empty_object_keys(child, &format!("{path}/{key}"));
            }
        }
        Value::Array(items) => {
            for (index, child) in items.iter().enumerate() {
                assert_no_empty_object_keys(child, &format!("{path}/{index}"));
            }
        }
        _ => {}
    }
}

fn assert_valid(schema_path: &str, example_path: &str) {
    let schema = read_json(&repository_path(schema_path));
    assert!(
        schema.get("$schema").is_some(),
        "{schema_path} has no $schema keyword"
    );
    assert!(
        schema.get("$id").is_some(),
        "{schema_path} has no $id keyword"
    );
    assert_no_empty_object_keys(&schema, schema_path);
    let example = read_json(&repository_path(example_path));
    let validator = jsonschema::validator_for(&schema)
        .unwrap_or_else(|error| panic!("invalid schema {schema_path}: {error}"));
    let errors: Vec<String> = validator
        .iter_errors(&example)
        .map(|error| error.to_string())
        .collect();
    assert!(
        errors.is_empty(),
        "{example_path} failed {schema_path}:\n{}",
        errors.join("\n")
    );
}

#[test]
fn fixed_source_duration_request_has_typed_inclusive_bounds() {
    let schema = read_json(&repository_path("schemas/optimizer-request-v1.schema.json"));
    let mut request = read_json(&repository_path(
        "fixtures/synthetic/automatic-bridge-request.json",
    ));
    request["extension"] = serde_json::json!({
        "mode": "fixed_source_extension", "target_track_count": 3,
        "duration_target": {"source_ms": 200000, "minimum_ms": 300000, "maximum_ms": 330000}
    });
    let validator = jsonschema::validator_for(&schema).unwrap();
    assert!(validator.is_valid(&request));
    request["extension"]["duration_target"]["minimum_ms"] = serde_json::json!(-1);
    assert!(!validator.is_valid(&request));
    request["extension"]["duration_target"]["minimum_ms"] = serde_json::json!(300000);
    request["extension"]["mode"] = serde_json::json!("none");
    assert!(!validator.is_valid(&request));
}

#[test]
fn fixed_source_duration_result_accepts_zero_additions_only_with_duration_proof() {
    let root = read_json(&repository_path(
        "schemas/bridge-analysis-artifact-v1.schema.json",
    ));
    let schema = serde_json::json!({"$schema": root["$schema"], "$defs": root["$defs"],
        "$ref": "#/$defs/fixed_source_extension_selection_preview"});
    let validator = jsonschema::validator_for(&schema).unwrap();
    let mut preview = serde_json::json!({
        "mode":"fixed_source_extension", "processing_order":"full-source-relevance-then-complete-membership-route",
        "target_track_count":2,"requested_added_tracks":0,"feasible":true,"added_track_count":0,
        "original_subsequence_preserved":true,"unique_membership":true,"relevance_reference_track_count":2,
        "relevance_summary":{"minimum_distance":0,"mean_distance":0,"maximum_distance":0},
        "route_summary":{"strategy":"adaptive","transition_sum":0,"worst_transition":0,"objective":0,"arc_error":0},
        "acceptance_proofs":{"exact_target_satisfied":true,"all_source_tracks_retained_once":true,
            "all_additions_from_local_inventory":true,"unique_membership":true,"artist_repeat_window_satisfied":true,
            "album_repeat_window_satisfied":true,"track_repeat_window_satisfied_by_unique_membership":true},
        "final_sequence":[{"position":0,"kind":"original","track_id":"a"},{"position":1,"kind":"original","track_id":"b"}],
        "selected_additions":[], "duration_result":{"source_ms":120000,"minimum_ms":100000,"maximum_ms":130000,"actual_ms":120000}
    });
    assert!(validator.is_valid(&preview));
    preview.as_object_mut().unwrap().remove("duration_result");
    assert!(!validator.is_valid(&preview));
}

#[test]
fn published_examples_satisfy_their_v1_contracts() {
    for (schema, example) in [
        (
            "schemas/optimizer-request-v1.schema.json",
            "examples/reorder-only-request.json",
        ),
        (
            "schemas/optimizer-request-v1.schema.json",
            "fixtures/synthetic/adaptive-scoring-request.json",
        ),
        (
            "schemas/optimizer-request-v1.schema.json",
            "fixtures/synthetic/automatic-bridge-request.json",
        ),
        (
            "schemas/optimizer-request-v1.schema.json",
            "fixtures/synthetic/semantic-bridge-request.json",
        ),
        (
            "schemas/optimizer-request-v1.schema.json",
            "fixtures/synthetic/automatic-preview-request.json",
        ),
        (
            "schemas/optimizer-request-v1.schema.json",
            "fixtures/synthetic/exact-count-request.json",
        ),
        (
            "schemas/optimizer-request-v1.schema.json",
            "fixtures/synthetic/exact-count-infeasible-request.json",
        ),
        (
            "schemas/optimizer-request-v1.schema.json",
            "fixtures/synthetic/preserve-automatic-request.json",
        ),
        (
            "schemas/optimizer-request-v1.schema.json",
            "fixtures/synthetic/preserve-exact-count-request.json",
        ),
        (
            "schemas/optimizer-request-v1.schema.json",
            "fixtures/synthetic/preserve-multi-track-gap-request.json",
        ),
        (
            "schemas/optimizer-request-v1.schema.json",
            "fixtures/synthetic/fixed-gap-count-request.json",
        ),
        (
            "schemas/optimizer-request-v1.schema.json",
            "fixtures/synthetic/preserve-endpoint-slots-request.json",
        ),
        (
            "schemas/semantic-evidence-v1.schema.json",
            "examples/semantic-evidence-empty.json",
        ),
        (
            "schemas/semantic-evidence-v1.schema.json",
            "fixtures/synthetic/semantic-evidence-mixed.json",
        ),
        (
            "schemas/progress-event-v1.schema.json",
            "examples/progress-event.json",
        ),
        (
            "schemas/optimizer-result-v1.schema.json",
            "examples/success-result.json",
        ),
        (
            "schemas/scoring-artifact-v1.schema.json",
            "fixtures/synthetic/expected-native-scoring-v1.json",
        ),
        (
            "schemas/route-artifact-v1.schema.json",
            "fixtures/synthetic/expected-native-route-v1.json",
        ),
        (
            "schemas/bridge-analysis-artifact-v1.schema.json",
            "fixtures/synthetic/expected-native-bridge-analysis-v1.json",
        ),
        (
            "schemas/bridge-analysis-artifact-v1.schema.json",
            "fixtures/synthetic/expected-native-semantic-bridge-analysis-v1.json",
        ),
        (
            "schemas/bridge-analysis-artifact-v1.schema.json",
            "fixtures/synthetic/expected-native-automatic-preview-v1.json",
        ),
        (
            "schemas/bridge-analysis-artifact-v1.schema.json",
            "fixtures/synthetic/expected-native-exact-count-v1.json",
        ),
        (
            "schemas/bridge-analysis-artifact-v1.schema.json",
            "fixtures/synthetic/expected-native-exact-count-infeasible-v1.json",
        ),
        (
            "schemas/bridge-analysis-artifact-v1.schema.json",
            "fixtures/synthetic/expected-native-preserve-automatic-v1.json",
        ),
        (
            "schemas/bridge-analysis-artifact-v1.schema.json",
            "fixtures/synthetic/expected-native-preserve-exact-count-v1.json",
        ),
        (
            "schemas/bridge-analysis-artifact-v1.schema.json",
            "fixtures/synthetic/expected-native-preserve-multi-track-gap-v1.json",
        ),
        (
            "schemas/bridge-analysis-artifact-v1.schema.json",
            "fixtures/synthetic/expected-native-preserve-endpoint-slots-v1.json",
        ),
    ] {
        assert_valid(schema, example);
    }
}

#[test]
fn optimizer_request_contract_rejects_legacy_play_count_artifact() {
    let schema = read_json(&repository_path("schemas/optimizer-request-v1.schema.json"));
    let validator = jsonschema::validator_for(&schema).unwrap();
    let mut request = read_json(&repository_path(
        "fixtures/synthetic/adaptive-scoring-request.json",
    ));
    request["artifacts"]["play_counts"] = serde_json::json!({
        "path": "/legacy/play-counts.json",
        "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
        "schema_identity": "lms-play-counts-v1"
    });

    assert!(
        !validator.is_valid(&request),
        "the SPI migration must not retain the full-library play-count artifact"
    );
}

#[test]
fn optimizer_request_contract_accepts_v3_and_rejects_unknown_guidance_versions() {
    let schema = read_json(&repository_path("schemas/optimizer-request-v1.schema.json"));
    let validator = jsonschema::validator_for(&schema).unwrap();
    let mut request = read_json(&repository_path(
        "fixtures/synthetic/adaptive-scoring-request.json",
    ));
    request["guidance_addons"] = serde_json::json!([{"id":"library-signals-guidance","program":"/trusted/provider","spi_version":3}]);
    assert!(validator.is_valid(&request));
    request["guidance_addons"][0]["spi_version"] = Value::from(4);
    assert!(!validator.is_valid(&request));
}

#[test]
fn optimizer_request_contract_accepts_bounded_guidance_channel_targets() {
    let schema = read_json(&repository_path("schemas/optimizer-request-v1.schema.json"));
    let validator = jsonschema::validator_for(&schema).unwrap();
    let mut request = read_json(&repository_path(
        "fixtures/synthetic/adaptive-scoring-request.json",
    ));
    request["guidance_policy"] = serde_json::json!([
        {
            "provider_id": "lastfm-guidance",
            "channel": "lastfm_track",
            "weight": 1.0,
            "target_percent": 75
        }
    ]);

    assert!(validator.is_valid(&request));

    request["guidance_policy"][0]["target_percent"] = Value::from(101);
    assert!(!validator.is_valid(&request));
}

#[test]
fn semantic_contract_rejects_cross_kind_and_recording_collection_edges() {
    let schema = read_json(&repository_path("schemas/semantic-evidence-v1.schema.json"));
    let validator = jsonschema::validator_for(&schema).unwrap();
    let example = read_json(&repository_path(
        "fixtures/synthetic/semantic-evidence-mixed.json",
    ));

    let mut cross_kind = example.clone();
    cross_kind["edges"][0]["candidate"]["kind"] = Value::String("artist".to_owned());
    assert!(!validator.is_valid(&cross_kind));

    let mut recording_collection = example;
    recording_collection["edges"][0]["scope"] = Value::String("collection_fallback".to_owned());
    assert!(!validator.is_valid(&recording_collection));
}

#[test]
fn automatic_preview_contract_binds_reasons_to_selected_bridge_payloads() {
    let schema = read_json(&repository_path(
        "schemas/bridge-analysis-artifact-v1.schema.json",
    ));
    let validator = jsonschema::validator_for(&schema).unwrap();
    let example = read_json(&repository_path(
        "fixtures/synthetic/expected-native-automatic-preview-v1.json",
    ));

    let mut selected_without_bridge = example.clone();
    selected_without_bridge["selection_preview"]["decisions"][1]["selected_bridge"] = Value::Null;
    assert!(!validator.is_valid(&selected_without_bridge));

    let mut skipped_with_bridge = example;
    let bridge =
        skipped_with_bridge["selection_preview"]["decisions"][1]["selected_bridge"].clone();
    skipped_with_bridge["selection_preview"]["decisions"][0]["selected_bridge"] = bridge;
    assert!(!validator.is_valid(&skipped_with_bridge));
}

#[test]
fn automatic_request_requires_a_budget_and_trigger() {
    let schema = read_json(&repository_path("schemas/optimizer-request-v1.schema.json"));
    let validator = jsonschema::validator_for(&schema).unwrap();
    let example = read_json(&repository_path(
        "fixtures/synthetic/automatic-preview-request.json",
    ));

    let mut without_budget = example.clone();
    without_budget["extension"]
        .as_object_mut()
        .unwrap()
        .remove("max_added_tracks");
    assert!(!validator.is_valid(&without_budget));

    let mut without_trigger = example;
    without_trigger["extension"]
        .as_object_mut()
        .unwrap()
        .remove("trigger_percentile");
    assert!(!validator.is_valid(&without_trigger));
}

#[test]
fn candidate_genre_policy_is_typed_and_closed() {
    let schema = read_json(&repository_path("schemas/optimizer-request-v1.schema.json"));
    let validator = jsonschema::validator_for(&schema).unwrap();
    let mut request = read_json(&repository_path(
        "fixtures/synthetic/automatic-preview-request.json",
    ));
    request["candidate_policy"] = serde_json::json!({
        "genre": {
            "restrict_genres": true,
            "exclude_christmas": true,
            "genre_groups": [["Rock", "Hard Rock"], ["Jazz*"]],
            "match_all_genres": false,
            "use_track_genre": true
        }
    });
    assert!(validator.is_valid(&request));

    let mut string_boolean = request.clone();
    string_boolean["candidate_policy"]["genre"]["exclude_christmas"] =
        Value::String("1".to_owned());
    assert!(!validator.is_valid(&string_boolean));

    let mut empty_group = request.clone();
    empty_group["candidate_policy"]["genre"]["genre_groups"] = serde_json::json!([[]]);
    assert!(!validator.is_valid(&empty_group));

    request["candidate_policy"]["genre"]["unknown_setting"] = Value::Bool(true);
    assert!(!validator.is_valid(&request));
}

#[test]
fn destination_route_requires_locked_endpoints_and_exact_count_when_requested() {
    let schema = read_json(&repository_path("schemas/optimizer-request-v1.schema.json"));
    let validator = jsonschema::validator_for(&schema).unwrap();
    let mut request = read_json(&repository_path(
        "fixtures/synthetic/automatic-preview-request.json",
    ));
    let source = request["source_tracks"].as_array().unwrap();
    let start = source[source.len() - 2]["id"].clone();
    let destination = source[source.len() - 1]["id"].clone();
    request["route"]["ordering_policy"] = Value::String("queue_destination".to_owned());
    request["route"]["start_track_id"] = start;
    request["route"]["destination_track_id"] = destination;
    request["route"]["destination_track_ids"] =
        serde_json::json!([request["route"]["destination_track_id"].clone()]);
    request["extension"] = serde_json::json!({
        "mode": "destination_route",
        "destination_mode": "automatic",
        "candidate_limit": 8,
        "shortlist_limit": 256,
        "max_added_tracks": 4,
        "trigger_percentile": 0.7
    });
    assert!(validator.is_valid(&request));

    let mut duplicate_block = request.clone();
    let destination = duplicate_block["route"]["destination_track_id"].clone();
    duplicate_block["route"]["destination_track_ids"] =
        Value::Array(vec![destination.clone(), destination]);
    assert!(!validator.is_valid(&duplicate_block));

    let mut with_repeated_history = request.clone();
    let history_track = with_repeated_history["source_tracks"][0].clone();
    with_repeated_history["history_tracks"] =
        Value::Array(vec![history_track.clone(), history_track]);
    assert!(validator.is_valid(&with_repeated_history));

    let mut with_rejoin = request.clone();
    with_rejoin["route"]["rejoin_track_id"] = with_rejoin["source_tracks"][0]["id"].clone();
    assert!(validator.is_valid(&with_rejoin));

    let mut non_destination_with_history = with_repeated_history.clone();
    non_destination_with_history["extension"] = serde_json::json!({"mode": "none"});
    non_destination_with_history["route"]["ordering_policy"] =
        Value::String("preserve_order".to_owned());
    non_destination_with_history["route"]
        .as_object_mut()
        .unwrap()
        .remove("start_track_id");
    non_destination_with_history["route"]
        .as_object_mut()
        .unwrap()
        .remove("destination_track_id");
    non_destination_with_history["route"]["rejoin_track_id"] =
        non_destination_with_history["source_tracks"][0]["id"].clone();
    assert!(!validator.is_valid(&non_destination_with_history));

    request["extension"]["search_effort"] = Value::String("fast".to_owned());
    assert!(validator.is_valid(&request));
    request["extension"]["min_added_tracks"] = Value::from(2);
    assert!(validator.is_valid(&request));
    let mut invalid_effort = request.clone();
    request["extension"]["direct_transition_caution"] = Value::String("cautious".to_owned());
    assert!(validator.is_valid(&request));
    request["extension"]
        .as_object_mut()
        .unwrap()
        .remove("direct_transition_caution");

    invalid_effort["extension"]["search_effort"] = Value::String("unbounded".to_owned());
    assert!(!validator.is_valid(&invalid_effort));

    let mut without_start = request.clone();
    without_start["route"]
        .as_object_mut()
        .unwrap()
        .remove("start_track_id");
    assert!(!validator.is_valid(&without_start));

    let mut wrong_policy = request.clone();
    wrong_policy["route"]["ordering_policy"] = Value::String("preserve_order".to_owned());
    assert!(!validator.is_valid(&wrong_policy));

    let mut exact_without_count = request.clone();
    exact_without_count["extension"]["destination_mode"] = Value::String("exact".to_owned());
    assert!(!validator.is_valid(&exact_without_count));

    exact_without_count["extension"]
        .as_object_mut()
        .unwrap()
        .remove("min_added_tracks");
    assert!(!validator.is_valid(&exact_without_count));
    exact_without_count["extension"]["additional_track_count"] = Value::from(2);
    assert!(validator.is_valid(&exact_without_count));

    let mut non_destination_with_locks = request;
    non_destination_with_locks["extension"] = serde_json::json!({"mode": "none"});

    let mut exact_with_caution = exact_without_count.clone();
    exact_with_caution["extension"]["direct_transition_caution"] =
        Value::String("cautious".to_owned());
    assert!(!validator.is_valid(&exact_with_caution));
    non_destination_with_locks["route"]["ordering_policy"] =
        Value::String("preserve_order".to_owned());
    assert!(!validator.is_valid(&non_destination_with_locks));
}
#[test]
fn exact_count_request_requires_the_requested_addition_count() {
    let schema = read_json(&repository_path("schemas/optimizer-request-v1.schema.json"));
    let validator = jsonschema::validator_for(&schema).unwrap();
    let mut example = read_json(&repository_path(
        "fixtures/synthetic/exact-count-request.json",
    ));
    example["extension"]
        .as_object_mut()
        .unwrap()
        .remove("additional_track_count");
    assert!(!validator.is_valid(&example));
}

#[test]
fn fixed_gap_count_requires_one_to_eight_tracks_and_rejects_other_amount_fields() {
    let schema = read_json(&repository_path("schemas/optimizer-request-v1.schema.json"));
    let validator = jsonschema::validator_for(&schema).unwrap();
    let mut request = read_json(&repository_path(
        "fixtures/synthetic/preserve-multi-track-gap-request.json",
    ));
    request["extension"] = serde_json::json!({
        "mode": "fixed_gap_count",
        "tracks_per_gap": 2,
        "candidate_limit": 8,
        "shortlist_limit": 256,
        "gap_context_mode": "rolling"
    });
    assert!(validator.is_valid(&request));

    let mut zero = request.clone();
    zero["extension"]["tracks_per_gap"] = Value::from(0);
    assert!(!validator.is_valid(&zero));

    let mut excessive = request.clone();
    excessive["extension"]["tracks_per_gap"] = Value::from(9);
    assert!(!validator.is_valid(&excessive));

    let mut contradictory_total = request.clone();
    contradictory_total["extension"]["additional_track_count"] = Value::from(6);
    assert!(!validator.is_valid(&contradictory_total));

    let mut endpoint = request;
    endpoint["extension"]["allow_opening_track"] = Value::Bool(true);
    assert!(!validator.is_valid(&endpoint));
}

#[test]
fn repeat_window_repair_requires_a_global_budget_and_rejects_target_fields() {
    let schema = read_json(&repository_path("schemas/optimizer-request-v1.schema.json"));
    let validator = jsonschema::validator_for(&schema).unwrap();
    let mut request = read_json(&repository_path(
        "fixtures/synthetic/preserve-multi-track-gap-request.json",
    ));
    request["extension"] = serde_json::json!({
        "mode": "repeat_window_repair",
        "max_added_tracks": 20,
        "candidate_limit": 16,
        "shortlist_limit": 256,
        "gap_context_mode": "rolling"
    });
    assert!(validator.is_valid(&request));

    let mut without_budget = request.clone();
    without_budget["extension"]
        .as_object_mut()
        .unwrap()
        .remove("max_added_tracks");
    assert!(!validator.is_valid(&without_budget));

    let mut fixed_count = request.clone();
    fixed_count["extension"]["tracks_per_gap"] = Value::from(2);
    assert!(!validator.is_valid(&fixed_count));

    let mut target_count = request.clone();
    target_count["extension"]["target_track_count"] = Value::from(24);
    assert!(!validator.is_valid(&target_count));

    let mut exact_count = request;
    exact_count["extension"]["additional_track_count"] = Value::from(8);
    assert!(!validator.is_valid(&exact_count));
}

#[test]
fn multi_track_gap_bound_requires_exact_count_and_preserve_order() {
    let schema = read_json(&repository_path("schemas/optimizer-request-v1.schema.json"));
    let validator = jsonschema::validator_for(&schema).unwrap();
    let example = read_json(&repository_path(
        "fixtures/synthetic/preserve-multi-track-gap-request.json",
    ));
    assert!(validator.is_valid(&example));

    let mut zero_bound = example.clone();
    zero_bound["extension"]["max_tracks_per_gap"] = Value::from(0);
    assert!(!validator.is_valid(&zero_bound));

    let mut excessive_bound = example.clone();
    excessive_bound["extension"]["max_tracks_per_gap"] = Value::from(9);
    assert!(!validator.is_valid(&excessive_bound));

    let mut automatic = example.clone();
    automatic["extension"]["mode"] = Value::String("automatic".to_owned());
    assert!(!validator.is_valid(&automatic));

    let mut optimized = example;
    optimized["route"]["ordering_policy"] = Value::String("optimize_order".to_owned());
    assert!(!validator.is_valid(&optimized));
}

#[test]
fn endpoint_slots_require_exact_count_mode() {
    let schema = read_json(&repository_path("schemas/optimizer-request-v1.schema.json"));
    let validator = jsonschema::validator_for(&schema).unwrap();
    let example = read_json(&repository_path(
        "fixtures/synthetic/preserve-endpoint-slots-request.json",
    ));
    assert!(validator.is_valid(&example));

    let mut automatic = example;
    automatic["extension"]["mode"] = Value::String("automatic".to_owned());
    automatic["extension"]["max_added_tracks"] = Value::from(4);
    automatic["extension"]["trigger_percentile"] = Value::from(0.7);
    automatic["extension"]
        .as_object_mut()
        .unwrap()
        .remove("additional_track_count");
    assert!(!validator.is_valid(&automatic));
}

#[test]
fn endpoint_decision_contract_binds_reason_to_selected_track() {
    let schema = read_json(&repository_path(
        "schemas/bridge-analysis-artifact-v1.schema.json",
    ));
    let validator = jsonschema::validator_for(&schema).unwrap();
    let example = read_json(&repository_path(
        "fixtures/synthetic/expected-native-preserve-endpoint-slots-v1.json",
    ));

    let mut selected_without_track = example.clone();
    selected_without_track["selection_preview"]["endpoint_decisions"][0]["selected_track"] =
        Value::Null;
    assert!(!validator.is_valid(&selected_without_track));

    let mut skipped_with_track = example;
    skipped_with_track["selection_preview"]["endpoint_decisions"][0]["reason"] =
        Value::String("not_selected".to_owned());
    assert!(!validator.is_valid(&skipped_with_track));
}

#[test]
fn exact_count_contract_never_represents_infeasibility_as_a_partial_route() {
    let schema = read_json(&repository_path(
        "schemas/bridge-analysis-artifact-v1.schema.json",
    ));
    let validator = jsonschema::validator_for(&schema).unwrap();
    let feasible = read_json(&repository_path(
        "fixtures/synthetic/expected-native-exact-count-v1.json",
    ));
    let infeasible = read_json(&repository_path(
        "fixtures/synthetic/expected-native-exact-count-infeasible-v1.json",
    ));

    let requested = feasible["selection_preview"]["requested_added_tracks"]
        .as_u64()
        .unwrap();
    let bridge_count = feasible["selection_preview"]["final_sequence"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|entry| entry["kind"] == "bridge")
        .count() as u64;
    assert_eq!(bridge_count, requested);
    assert_eq!(
        feasible["selection_preview"]["added_track_count"]
            .as_u64()
            .unwrap(),
        requested
    );

    assert_eq!(infeasible["selection_preview"]["added_track_count"], 0);
    assert!(infeasible["selection_preview"]["final_sequence"].is_null());
    assert!(infeasible["selection_preview"]["decisions"]
        .as_array()
        .unwrap()
        .is_empty());

    let mut infeasible_with_partial = infeasible.clone();
    infeasible_with_partial["selection_preview"]["final_sequence"] =
        feasible["selection_preview"]["final_sequence"].clone();
    assert!(!validator.is_valid(&infeasible_with_partial));

    let mut feasible_without_route = feasible;
    feasible_without_route["selection_preview"]["final_sequence"] = Value::Null;
    assert!(!validator.is_valid(&feasible_without_route));
}

#[test]
fn preserve_order_artifacts_keep_source_ids_as_the_original_subsequence() {
    for path in [
        "fixtures/synthetic/expected-native-preserve-automatic-v1.json",
        "fixtures/synthetic/expected-native-preserve-exact-count-v1.json",
        "fixtures/synthetic/expected-native-preserve-multi-track-gap-v1.json",
        "fixtures/synthetic/expected-native-preserve-endpoint-slots-v1.json",
    ] {
        let artifact = read_json(&repository_path(path));
        assert_eq!(artifact["ordering_policy"], "preserve_order");
        assert_eq!(artifact["selected_strategy"], "preserve-order");
        assert_eq!(artifact["source_track_ids"], artifact["selected_track_ids"]);

        let original_ids = artifact["selection_preview"]["final_sequence"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|entry| entry["kind"] == "original")
            .map(|entry| entry["track_id"].clone())
            .collect::<Vec<_>>();
        assert_eq!(
            original_ids,
            artifact["source_track_ids"].as_array().unwrap().clone()
        );
    }
}

#[test]
fn multi_track_gap_artifact_exceeds_the_internal_gap_count_without_partial_output() {
    let artifact = read_json(&repository_path(
        "fixtures/synthetic/expected-native-preserve-multi-track-gap-v1.json",
    ));
    let preview = &artifact["selection_preview"];
    let source_count = artifact["source_track_ids"].as_array().unwrap().len();
    let requested = preview["requested_added_tracks"].as_u64().unwrap() as usize;
    assert!(requested > source_count - 1);
    assert_eq!(
        preview["added_track_count"].as_u64().unwrap() as usize,
        requested
    );
    assert_eq!(preview["search"]["max_tracks_per_gap"], 2);

    let mut selected_per_gap = std::collections::HashMap::<u64, usize>::new();
    for decision in preview["decisions"].as_array().unwrap() {
        if decision["reason"] == "selected" {
            *selected_per_gap
                .entry(decision["original_position"].as_u64().unwrap())
                .or_default() += 1;
        }
    }
    assert!(selected_per_gap.values().any(|count| *count > 1));
}

#[test]
fn endpoint_slot_artifact_exceeds_internal_capacity_only_by_explicit_opt_in() {
    let artifact = read_json(&repository_path(
        "fixtures/synthetic/expected-native-preserve-endpoint-slots-v1.json",
    ));
    let preview = &artifact["selection_preview"];
    let source_count = artifact["source_track_ids"].as_array().unwrap().len();
    let requested = preview["requested_added_tracks"].as_u64().unwrap() as usize;
    let per_gap = preview["search"]["max_tracks_per_gap"].as_u64().unwrap() as usize;
    let internal_capacity = (source_count - 1) * per_gap;

    assert!(requested > internal_capacity);
    assert_eq!(
        preview["added_track_count"].as_u64().unwrap() as usize,
        requested
    );
    assert_eq!(preview["endpoint_policy"]["maximum_opening_tracks"], 1);
    assert_eq!(preview["endpoint_policy"]["maximum_closing_tracks"], 1);
    assert_eq!(preview["endpoint_decisions"].as_array().unwrap().len(), 2);
    assert!(preview["endpoint_decisions"]
        .as_array()
        .unwrap()
        .iter()
        .all(|decision| decision["reason"] == "selected"));
    let sequence = preview["final_sequence"].as_array().unwrap();
    assert_eq!(sequence.first().unwrap()["kind"], "bridge");
    assert_eq!(sequence.last().unwrap()["kind"], "bridge");
}
