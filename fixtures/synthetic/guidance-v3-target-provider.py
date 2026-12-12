"""Deterministic independent provider for target-share conflict tests."""
import json
import sys

provider_id = sys.argv[1]
channels = []
for line in sys.stdin:
    request = json.loads(line)
    kind = request['type']
    if kind == 'describe':
        response = {'type':'manifest', 'spi_version':3, 'protocol':'bliss-guidance-jsonl-v3',
            'provider_id':provider_id, 'provider_version':'test', 'capabilities':[], 'channels':[
                {'channel':'artist', 'scopes':['global'], 'supported_host_policies':['target_share']},
                {'channel':'track', 'scopes':['global'], 'supported_host_policies':['bounded_influence']}]}
    elif kind == 'prepare':
        channels = [item['channel'] for item in request['selected_channels']]
        expected = request['options'].get('expected_resource')
        if expected is not None and request['resources'] != [expected]:
            response = {'type':'error', 'provider_id':provider_id, 'code':'BAD_RESOURCE',
                'message':'resource consistency was not preserved', 'retryable':False}
        else:
            response = {'type':'prepared', 'provider_id':provider_id, 'snapshot_id':'fixture', 'diagnostics':{}}
    elif kind == 'score':
        response = {'type':'scores', 'provider_id':provider_id, 'request_id':request['request_id'],
            'diagnostics':{}, 'signals':[{'candidate_id':candidate['candidate_id'], 'channel':channel,
                'scope':'global', 'score':0.5, 'confidence':1} for candidate in request['candidates'] for channel in channels]}
    elif kind == 'close':
        response = {'type':'closed', 'provider_id':provider_id}
    else:
        raise ValueError(kind)
    print(json.dumps(response), flush=True)
    if kind == 'close':
        break
