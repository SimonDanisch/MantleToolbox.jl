"""Live integration check against an already running Mantle chat API."""
import argparse
import json,time,urllib.error,urllib.request

def request(args, messages, cache=True, stream=False):
    payload={'model':args.model,'messages':messages,'max_tokens':16,'cache_prompt':cache,
             'stream':stream,'stream_options':{'include_usage':True} if stream else None}
    started=time.monotonic()
    req=urllib.request.Request(args.base_url+'/v1/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=240) as response:
        if stream:
            assert response.headers.get_content_type() == 'text/event-stream'
            chunks = [line.decode().strip()[6:] for line in response if line.startswith(b'data: ')]
            assert chunks.pop() == '[DONE]'
            events = list(map(json.loads, chunks))
            return (''.join(e['choices'][0]['delta'].get('content','') for e in events if e['choices']), events[-1]['usage'])
        result=json.load(response)
    result['wall_seconds']=round(time.monotonic()-started,3)
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:8092')
    parser.add_argument('--model', default='bonsai-27b')
    args = parser.parse_args()
    with urllib.request.urlopen(args.base_url+'/v1/models', timeout=10) as response:
        assert [model['id'] for model in json.load(response)['data']] == [args.model]
    history=[{'role':'system','content':'Follow the request. Reply with only the requested word.'}, {'role':'user','content':'Return exactly the word amber.'}]
    first=request(args, history)
    history += [{'role':'assistant','content':first['choices'][0]['message']['content']}, {'role':'user','content':'Now return exactly the word violet.'}]
    cached=request(args, history)
    fresh=request(args, history,cache=False)
    assert cached['usage']['prompt_tokens_details']['cached_tokens']>0,cached
    assert fresh['usage']['prompt_tokens_details']['cached_tokens']==0,fresh
    assert cached['choices'][0]['message']==fresh['choices'][0]['message'],(cached,fresh)
    streamed, usage = request(args, history,cache=False,stream=True)
    assert streamed == fresh['choices'][0]['message']['content']
    assert usage == fresh['usage']
    try:
        request(args, [{'role':'user','content':[{'type':'image_url','image_url':'unused'}]}])
    except urllib.error.HTTPError as error:
        assert error.code == 400
    else:
        raise AssertionError('The text endpoint accepted image content')
    unrelated=request(args, [{'role':'user','content':'Say exactly: hello.'}])
    assert unrelated['usage']['prompt_tokens_details']['cached_tokens']==0
    shortened=request(args, [{'role':'system','content':'Follow the request. Reply with only the requested word.'}])
    assert shortened['usage']['prompt_tokens_details']['cached_tokens']==0
    for label,r in [('first',first),('cached continuation',cached),('fresh comparison',fresh),('unrelated reset',unrelated),('shortened reset',shortened)]:
        print(json.dumps({'case':label,'text':r['choices'][0]['message']['content'],'usage':r['usage'],'timings':r['timings'],'wall_seconds':r['wall_seconds']}),flush=True)
    print('PASS: cached, fresh and streamed output match; unrelated and shortened histories reset safely',flush=True)
if __name__=='__main__':main()
