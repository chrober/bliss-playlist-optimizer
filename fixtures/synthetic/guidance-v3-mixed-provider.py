"""Synthetic JSONL provider for optimizer v3 mixed-scope integration tests."""
import json
import sys

prepared = False
bounded = len(sys.argv) > 1 and sys.argv[1] == 'bounded'
for line in sys.stdin:
    request = json.loads(line)
    kind = request['type']
    if kind == 'describe':
        response = {
            'type': 'manifest', 'spi_version': 3, 'provider_id': 'mixed-provider',
            'provider_version': 'test', 'protocol': 'bliss-guidance-jsonl-v3',
            'capabilities': [], 'channels': [
                {'channel': 'edge_only', 'scopes': ['edge'], 'supported_host_policies': ['bounded_influence']},
                {'channel': 'global_only', 'scopes': ['global'], 'supported_host_policies': ['bounded_influence']},
                {'channel': 'both', 'scopes': ['edge', 'global'], 'supported_host_policies': ['bounded_influence']},
            ],
        }
        if bounded:
            response['max_candidates_per_score'] = 200
            for channel in response['channels']:
                channel['required_capabilities'] = ['bounded_score_batches_v1']
    elif kind == 'prepare':
        assert not prepared
        prepared = True
        response = {'type': 'prepared', 'provider_id': 'mixed-provider', 'snapshot_id': 'test', 'diagnostics': {}}
    elif kind == 'score':
        assert prepared and (not bounded or len(request['candidates']) <= 200)
        scope = request['context']['scope']
        channels = ['edge_only', 'both'] if scope == 'edge' else ['global_only', 'both']
        response = {
            'type': 'scores', 'provider_id': 'mixed-provider', 'request_id': request['request_id'], 'diagnostics': {},
            'signals': [
                {'candidate_id': candidate['candidate_id'], 'channel': channel, 'scope': scope,
                 'score': 0.5, 'confidence': 1.0,
                 'explanations': [{'message_key': 'fixture_match', 'parameters': {'count': 2}}]}
                for candidate in request['candidates'] for channel in channels
            ],
        }
    elif kind == 'close':
        response = {'type': 'closed', 'provider_id': 'mixed-provider'}
    else:
        raise ValueError(kind)
    print(json.dumps(response), flush=True)
    if kind == 'close':
        break
