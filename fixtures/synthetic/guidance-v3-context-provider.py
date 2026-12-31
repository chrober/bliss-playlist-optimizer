"""Strict context provider exercising an optimizer's actual JSONL session."""
import json
import sys

anchors = set()
for line in sys.stdin:
    request = json.loads(line)
    kind = request['type']
    if kind == 'describe':
        response = {'type':'manifest', 'spi_version':3, 'protocol':'bliss-guidance-jsonl-v3',
            'provider_id':'context-provider', 'provider_version':'test', 'capabilities':[],
            'channels':[{'channel':'similarity', 'scopes':['global','edge'],
                'supported_host_policies':['bounded_influence']}]}
        if len(sys.argv) > 1 and sys.argv[1] == 'edge-only':
            response['channels'][0]['scopes'] = ['edge']
    elif kind == 'prepare':
        anchors = {item['anchor_id'] for item in request['anchors']}
        response = {'type':'prepared', 'provider_id':'context-provider', 'snapshot_id':'fixture', 'diagnostics':{}}
    elif kind == 'score':
        context = request['context']
        referenced = [context.get('left_anchor_id'), context.get('right_anchor_id')] + context['context_track_ids']
        if any(value is not None and value not in anchors for value in referenced):
            response = {'type':'error', 'provider_id':'context-provider', 'code':'INVALID_CONTEXT',
                'message':'score context references an unprepared anchor', 'retryable':False}
        elif request['request_id'] == 'provider-error':
            response = {'type':'error', 'provider_id':'context-provider', 'code':'TEST_FAILURE',
                'message':'specific provider failure', 'retryable':False}
        else:
            response = {'type':'scores', 'provider_id':'context-provider', 'request_id':request['request_id'],
                'diagnostics':{}, 'signals':[{'candidate_id':item['candidate_id'], 'channel':'similarity',
                    'scope':context['scope'], 'score':0.5, 'confidence':1} for item in request['candidates']]}
    elif kind == 'close':
        response = {'type':'closed', 'provider_id':'context-provider'}
    print(json.dumps(response), flush=True)
    if kind == 'close':
        break
