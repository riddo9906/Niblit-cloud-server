import json
import threading
import httpx
import pytest

from app.shared_gguf import SharedGGUFEngine,delegated_token
from fastapi import HTTPException

def setup(monkeypatch,tmp_path,kind='ok'):
    key=tmp_path/'key';key.write_text('synthetic-test-key-at-least-32-chars')
    monkeypatch.setenv('NIBLIT_CLOUD_GGUF_KEY_FILE',str(key));calls=[];real=httpx.Client
    def handler(req):
        body=json.loads(req.content);calls.append((req.url.port,req.url.path,body))
        if req.url.port==8766:
            if kind=='reject':return httpx.Response(400,json={'error':'controlled context rejection'})
            if kind=='timeout':raise httpx.ReadTimeout('synthetic',request=req)
            return httpx.Response(200,json={'choices':[{'message':{'content':'4','tool_calls':[]},'finish_reason':'stop'}],'usage':{'total_tokens':4}})
        if req.url.path.endswith('acquire'):return httpx.Response(200,json={'token':'s'*40})
        return httpx.Response(400 if kind=='denied' else 200,json={'state':'ok'})
    monkeypatch.setattr('app.shared_gguf.httpx.Client',lambda **kw:real(transport=httpx.MockTransport(handler),**kw))
    return calls

def test_delegation_preserves_parent(monkeypatch,tmp_path):
    calls=setup(monkeypatch,tmp_path);marker=delegated_token.set('p'*40)
    try:r=SharedGGUFEngine().chat([],0,8)
    finally:delegated_token.reset(marker)
    assert r.text=='4' and len(calls)==3 and calls[0][2]['token']=='p'*40 and calls[-1][2]['complete']
    assert not any(c[1].endswith(('acquire','finish')) for c in calls)

def test_direct_client_owns_one_task(monkeypatch,tmp_path):
    calls=setup(monkeypatch,tmp_path);assert SharedGGUFEngine().chat([],0,8).text=='4'
    assert calls[0][1].endswith('acquire') and calls[-1][1].endswith('finish')

@pytest.mark.parametrize('kind',['denied','timeout'])
def test_failure_no_retry_or_fallback(monkeypatch,tmp_path,kind):
    calls=setup(monkeypatch,tmp_path,kind);marker=delegated_token.set('p'*40)
    try:
        with pytest.raises((HTTPException,httpx.ReadTimeout)):SharedGGUFEngine().chat([],0,8)
    finally:delegated_token.reset(marker)
    assert sum(c[0]==8766 for c in calls)==(1 if kind=='timeout' else 0)
    if kind=='timeout':assert calls[-1][2]['uncertain']


@pytest.mark.parametrize('stream',[False,True])
def test_real_cloud_route_propagates_lease_including_stream(monkeypatch,tmp_path,stream):
    from fastapi.testclient import TestClient
    from app.main import ModelManager,create_app
    calls=setup(monkeypatch,tmp_path)
    monkeypatch.setenv('NIBLIT_CLOUD_SHARED_GGUF','1')
    manager=ModelManager({'qwen2.5-coder-3b':'not-loaded.gguf'},'qwen2.5-coder-3b')
    with TestClient(create_app(model_manager=manager)) as client:
        r=client.post('/v1/chat/completions',headers={'x-niblit-task-token':'p'*40},json={'model':'qwen2.5-coder-3b','messages':[{'role':'user','content':'2+2'}],'max_tokens':8,'stream':stream})
    assert r.status_code==200
    assert calls[0][2]['token']=='p'*40
    assert not any(c[1].endswith(('acquire','finish')) for c in calls)
    assert '[DONE]' in r.text if stream else r.json()['choices'][0]['message']['content']=='4'


def test_definite_model_rejection_completes_failed_child_without_quarantine(monkeypatch,tmp_path):
    calls=setup(monkeypatch,tmp_path,'reject');marker=delegated_token.set('p'*40)
    try:
        with pytest.raises(HTTPException) as error:SharedGGUFEngine().chat([],0,8)
    finally:delegated_token.reset(marker)
    assert error.value.status_code==400
    assert calls[-1][2]['complete'] and calls[-1][2]['uncertain'] is False
    assert sum(c[0]==8766 for c in calls)==1

def test_tool_schemas_consume_context_without_being_removed():
    from app.main import ModelManager
    manager=ModelManager({'qwen2.5-coder-3b':'unused'},'qwen2.5-coder-3b')
    tools=[{'type':'function','function':{'name':'read_status','description':'description '*100,'parameters':{'type':'object'}}}]
    messages=[{'role':'user','content':'context '*1000}]
    plain=manager.estimate_inference(messages,512)
    with_tools=manager.estimate_inference(messages,512,tools=tools)
    assert with_tools['prompt_tokens_estimate']>plain['prompt_tokens_estimate']
    assert tools[0]['function']['name']=='read_status'
    with pytest.raises(HTTPException) as error:manager.estimate_inference([],512,tools=[{'description':'x'*1000000}])
    assert error.value.status_code==413


def test_chat_request_accepts_native_tool_choice_and_json_response_format():
    from app.main import ChatCompletionRequest
    choice = {"type": "function", "function": {"name": "runtime_status"}}
    response_format = {"type": "json_schema", "json_schema": {"name": "planner", "schema": {"type": "object"}}}
    request = ChatCompletionRequest(
        model="qwen2.5-coder-3b",
        messages=[{"role": "user", "content": "status"}],
        tool_choice=choice,
        response_format=response_format,
    )
    assert request.tool_choice == choice
    assert request.response_format == response_format


def test_embedded_engine_preserves_tool_exchange_and_never_promotes_text_json():
    from app.main import GGUFEngine
    tools = [{"type": "function", "function": {"name": "runtime_status"}}]
    call = {"id": "call_1", "type": "function", "function": {
        "name": "runtime_status", "arguments": "{}"}}
    content = '```json\n{"name":"runtime_status","arguments":{}}\n```'

    class FakeLlama:
        def create_chat_completion(self, **kwargs):
            self.kwargs = kwargs
            return {"choices": [{"message": {"content": content, "tool_calls": None},
                                 "finish_reason": "stop"}]}

    engine = GGUFEngine.__new__(GGUFEngine)
    engine._model_meta = {"n_ctx": 4096}
    engine._lock = threading.Lock()
    engine._llm = FakeLlama()
    messages = [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call_1", "name": "runtime_status",
         "content": '{"status":"ok"}'},
    ]
    choice = {"type": "function", "function": {"name": "runtime_status"}}
    response_format = {"type": "json_object"}
    result = engine.chat(messages, 0.0, 64, tools=tools,
                         tool_choice=choice, response_format=response_format)

    assert result.text == content
    assert result.tool_calls is None
    assert engine._llm.kwargs["messages"][0]["tool_calls"] == [call]
    assert engine._llm.kwargs["messages"][1]["tool_call_id"] == "call_1"
    assert engine._llm.kwargs["tool_choice"] == choice
    assert engine._llm.kwargs["response_format"] == response_format


def test_embedded_engine_compiles_json_schema_to_native_grammar():
    # The native Windows profile intentionally omits llama-cpp-python and
    # delegates inference to the supervised llama.cpp server, which compiles the
    # grammar itself. Only an in-process engine can be checked here.
    pytest.importorskip("llama_cpp", reason="embedded grammar requires in-process llama_cpp")
    from app.main import GGUFEngine
    schema = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["tool"]},
            "tool_name": {"type": "string", "enum": ["runtime_status"]},
            "reason": {"type": "string"},
            "final_answer": {"type": "null"},
        },
        "required": ["action", "tool_name", "reason", "final_answer"],
        "additionalProperties": False,
    }

    class FakeLlama:
        def create_chat_completion(self, **kwargs):
            self.kwargs = kwargs
            return {"choices": [{"message": {"content": json.dumps({"action": "tool"}),
                                             "tool_calls": None},
                                 "finish_reason": "stop"}]}

    engine = GGUFEngine.__new__(GGUFEngine)
    engine._model_meta = {"n_ctx": 4096}
    engine._lock = threading.Lock()
    engine._llm = FakeLlama()
    result = engine.chat(
        [{"role": "user", "content": "choose a tool"}], 0.0, 64,
        response_format={"type": "json_schema",
                         "json_schema": {"name": "planner", "schema": schema}},
    )
    assert "grammar" in engine._llm.kwargs
    assert "response_format" not in engine._llm.kwargs
    assert result.text == json.dumps({"action": "tool"})


def test_shared_engine_forwards_native_tool_choice_and_response_format(monkeypatch, tmp_path):
    calls = setup(monkeypatch, tmp_path)
    schema = {"type": "function", "function": {"name": "runtime_status",
        "description": "read-only", "parameters": {"type": "object", "properties": {}}}}
    choice = {"type": "function", "function": {"name": "runtime_status"}}
    response_format = {"type": "json_object"}
    SharedGGUFEngine().chat([], 0, 8, tools=[schema], tool_choice=choice,
                            response_format=response_format)
    inference = next(call[2] for call in calls if call[0] == 8766)
    assert inference["tool_choice"] == choice
    assert inference["response_format"] == response_format