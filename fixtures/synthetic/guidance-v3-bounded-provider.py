"""Synthetic provider enforcing score batches within a single session."""
import json
import sys
import time

prepared = False
score_count = 0
fail_second = len(sys.argv) > 1 and sys.argv[1] == 'fail-second'
bad_second = len(sys.argv) > 1 and sys.argv[1] == 'bad-second'
timeout_second = len(sys.argv) > 1 and sys.argv[1] == 'timeout-second'
for line in sys.stdin:
    request = json.loads(line)
    kind = request['type']
    if kind == 'describe':
        response = {'type': 'manifest', 'spi_version': 3, 'provider_id': 'bounded-provider',
                    'provider_version': 'test', 'protocol': 'bliss-guidance-jsonl-v3',
                    'capabilities': [], 'max_candidates_per_score': 200,
                    'channels': [{'channel': 'rating', 'scopes': ['global'],
                                  'supported_host_policies': ['bounded_influence'],
                                  'required_capabilities': ['bounded_score_batches_v1']}]}
    elif kind == 'prepare':
        assert not prepared
        prepared = True
        response = {'type': 'prepared', 'provider_id': 'bounded-provider', 'diagnostics': {}}
    elif kind == 'score':
        assert prepared and len(request['candidates']) <= 200
        score_count += 1
        if timeout_second and score_count == 2:
            time.sleep(15)
        if fail_second and score_count == 2:
            response = {'type': 'error', 'provider_id': 'bounded-provider', 'code': 'fixture', 'message': 'second batch failed'}
        else:
            response = {'type': 'scores', 'provider_id': 'bounded-provider',
                        'request_id': request['request_id'], 'diagnostics': {},
                        'signals': [{'candidate_id': item['candidate_id'], 'channel': 'rating',
                                     'scope': 'global', 'score': 0.5, 'confidence': 1.0}
                                    for item in request['candidates']]}
            if bad_second and score_count == 2:
                response['signals'][0]['candidate_id'] = 'c000'
    elif kind == 'close':
        response = {'type': 'closed', 'provider_id': 'bounded-provider'}
    else:
        raise ValueError(kind)
    print(json.dumps(response), flush=True)
    if kind == 'close':
        break
