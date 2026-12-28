import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {createServer} from 'node:http';
import {existsSync} from 'node:fs';
import {copyFile, mkdir, mkdtemp, readFile, rm, symlink, writeFile} from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {expect, it} from 'vitest';

// Real Pi SDK and Web/Python bridge, deterministic OpenAI-compatible chat endpoint.
const [major, minor] = process.versions.node.split('.').map(Number);
const piAvailable = (major > 22 || (major === 22 && minor >= 19)) &&
  existsSync(new URL('./node_modules/@earendil-works/pi-coding-agent/package.json', import.meta.url));
it.runIf(piAvailable).each([
  ['source', undefined, 'experimental'],
  ['installed', '2', 'experimental'],
  ['source', '0', 'experimental'],
  ['source', undefined, 'adaptive', 'unsupported'],
  ['source', undefined, 'adaptive'],
  ['installed', undefined, 'adaptive'],
])('uses project tools and resumes the same project (%s, image limit %s, %s, %s)', async (layout, imageLimit, mode, endpoint) => {
  const videoSupported = endpoint !== 'unsupported';
  const requests = [];
  const auth = [];
  const testBash = mode === 'adaptive' && layout === 'installed' && process.platform === 'linux' &&
    process.env.PATH.split(path.delimiter).some(p => existsSync(path.join(p, 'bwrap')));
  let simultaneous = 0;
  const provider = createServer(async (req, res) => {
    let body = '';
    for await (const chunk of req) body += chunk;
    auth.push(req.headers.authorization);
    requests.push(JSON.parse(body));
    res.writeHead(200, {'Content-Type': 'text/event-stream'});
    const write = (delta, finish_reason = null) => res.write('data: ' + JSON.stringify({
      id: 'test', object: 'chat.completion.chunk', model: 'test-model', created: 1,
      choices: [{index: 0, delta, finish_reason}],
    }) + '\n\n');
    if (requests.length === 1) {
      write({role: 'assistant', tool_calls: [{index: 0, id: 'call_1', type: 'function', function: {
        name: 'write_file', arguments: JSON.stringify({path: mode + '/script.md', content: 'The lighthouse'}),
      }}]});
      write({}, 'tool_calls');
    } else if (testBash && requests.length === 3) {
      write({role: 'assistant', tool_calls: ['red', 'green'].map((color, index) => ({
        index, id: 'shot_' + index, type: 'function', function: {
          name: 'bash', arguments: JSON.stringify({path: 'adaptive/scene_0/shots/' + index + '/video.mp4',
            command: 'test -z "$VIMAX_LLM_API_KEY" && sleep 1 && ffmpeg -v error -y -f lavfi -i color=' +
              color + ':s=96x64:d=1 -threads 1 /out/video.mp4'}),
        },
      }))});
      write({}, 'tool_calls');
    } else {
      write({role: 'assistant', content: 'Saved the script.'});
      write({}, 'stop');
    }
    res.end('data: [DONE]\n\n');
  });
  provider.listen(0, '127.0.0.1');
  await once(provider, 'listening');
  const root = await mkdtemp(path.join(os.tmpdir(), 'vimax-pi-test-'));
  const source = path.dirname(fileURLToPath(import.meta.url));
  const client = layout === 'installed' ? path.join(root, '.vimax/clients/test/web') : source;
  if (layout === 'installed') {
    await mkdir(client, {recursive: true});
    for (const file of ['server.mjs', 'server-lib.mjs', 'config-store.mjs', 'experimental.mjs']) {
      await copyFile(path.join(source, file), path.join(client, file));
    }
    await symlink(path.join(source, 'node_modules'), path.join(client, 'node_modules'), 'junction');
  }
  const server = spawn(process.execPath, [path.join(client, 'server.mjs')], {
    env: {...process.env, VIMAX_WORKSPACE_ROOT: root, VIMAX_WEB_PORT: '0', VIMAX_WEB_HOST: '127.0.0.1',
      VIMAX_AGENT_ENTRY: layout === 'installed' ? path.resolve(source, '../main_agent.py') : undefined,
      VIMAX_EXPERIMENTAL_MAX_IMAGES: imageLimit,
      VIMAX_ADAPTIVE_RENDER_CONCURRENCY: '2',
      VIMAX_VIDEO_BASE_URL: videoSupported ? 'https://openrouter.ai/api/v1' : 'https://video.invalid/v1',
      VIMAX_VIDEO_MODEL: 'google/veo-3.1-lite',
      PYTHONPATH: '',
      VIMAX_PYTHON_CMD: process.env.VIMAX_PYTHON_CMD || 'python3',
      VIMAX_LLM_BASE_URL: 'http://127.0.0.1:' + provider.address().port + '/v1',
      VIMAX_LLM_API_KEY: 'test-only', VIMAX_LLM_MODEL: 'test-model'},
  });
  try {
    const [line] = await once(server.stdout, 'data');
    const url = String(line).trim().split(' ').at(-1);
    expect((await (await fetch(url + '/api/config')).json()).aspectRatios).toContain('16:9');
    const post = (route, body) => fetch(url + '/api/' + route, {method: 'POST',
      headers: {'content-type': 'application/json'}, body: JSON.stringify(body)});
    const {sessionId} = await (await post('agent/start', {mode, newSession: true})).json();
    expect(sessionId).toBeTruthy();
    expect((await (await fetch(url + '/api/sessions')).json()).sessions[0].creationMode).toBe(mode);
    const otherMode = mode === 'adaptive' ? 'experimental' : 'adaptive';
    expect((await post('agent/start', {sessionId, mode: otherMode})).status).toBe(409);
    const policy = {mentions: [], share: false};
    if (mode === 'adaptive') {
      const state = await (await post('adaptive', {sessionId, action: 'state'})).json();
      expect(state).not.toHaveProperty('limits');
      expect(state.caps.verified).toBe(videoSupported);
      expect((await post('adaptive', {sessionId, action: 'generate_video'})).status).toBe(400);
    }
    expect((await post('messages', {sessionId, text: 'wrong runtime'})).status).toBe(409);
    expect((await post('messages', {sessionId, mode, policy, text: 'Write the script'})).status).toBe(202);
    // History is persisted just before "done". Wait for the same idle snapshot as the UI.
    async function history() {
      const {body} = await fetch(url + '/api/events?session=' + sessionId);
      let text = '';
      const decoder = new TextDecoder();
      for await (const chunk of body) {
        text += decoder.decode(chunk, {stream: true});
        if (text.includes('\n\n')) break;
      }
      const snapshot = JSON.parse(text.split('\n')[0].slice(6));
      simultaneous = Math.max(simultaneous, snapshot.live?.generating?.length || 0);
      return snapshot.live ? [] : snapshot.messages;
    }
    await expect.poll(async () => (await history()).at(-1)?.text, {timeout: 15000}).toBe('Saved the script.');
    expect(await readFile(path.join(root, '.working_dir', sessionId, mode + '/script.md'), 'utf8')).toBe('The lighthouse');
    const system = requests[0].messages.find(m => m.role === 'system').content;
    if (mode === 'adaptive') {
      expect(system).toContain('adaptive/scene_N/storyboard.json');
      expect(system).toContain('Native ViMax tools are optional');
      expect(system).not.toContain('Never invoke a video model');
    } else {
      expect(system).toContain(imageLimit === '0' ? 'Image generation is disabled' : `Image generation limit this turn: ${imageLimit ?? 4}`);
      expect(system).toContain('Never invoke a video model');
    }
    expect(requests[0].tools.map(t => t.function.name).sort()).toEqual([
      'design_characters', ...(imageLimit === '0' ? [] : ['generate_image']), 'generate_script', 'generate_storyboard', 'list_files',
      'preview_render', 'read_file', 'bash', 'render_image', 'view_image', 'write_file',
      ...(mode === 'adaptive' ? ['plan_novel', 'plan_narrative', 'construct_camera_tree', 'detect_shot_boundaries', 'derive_camera_view',
        ...(videoSupported ? ['generate_video'] : []), 'inspect_video', 'compose_video', 'list_assets', 'resume_video',
        'save_decision', 'import_video', 'generate_character_views', 'generate_keyframe_candidates'] : []),
    ].sort());
    expect(requests[1].messages.some(m => m.role === 'tool' && JSON.stringify(m).includes('The lighthouse'))).toBe(true);
    expect(auth[0]).toBe('Bearer test-only');
    expect(JSON.stringify(requests)).not.toContain('test-only');
    expect((await (await post('agent/start', {mode, sessionId})).json()).sessionId).toBe(sessionId);
    if (testBash) {
      const folder = path.join(root, '.working_dir', sessionId, mode);
      await mkdir(path.join(folder, 'scene_0'));
      await writeFile(path.join(folder, 'characters.json'), '[]');
      await writeFile(path.join(folder, 'scene_0/storyboard.json'),
        JSON.stringify([0, 1].map(idx => ({idx, visual_desc: 'Color ' + idx}))));
    }
    expect((await post('messages', {mode, sessionId, text: 'Continue'})).status).toBe(202);
    await expect.poll(async () => (await history()).length, {timeout: 18000}).toBe(testBash ? 7 : 5);
    if (testBash) {
      expect(simultaneous).toBe(2);
      expect((await history()).filter(m => m.tool === 'bash').map(m => m.status)).toEqual(['done', 'done']);
      const state = await (await post('adaptive', {sessionId, action: 'state'})).json();
      expect(Object.keys(state.selected).sort()).toEqual(['scene_0/shots/0', 'scene_0/shots/1']);
    }
    expect(JSON.stringify(requests[2].messages)).toContain('Write the script');
    if (mode === 'adaptive') {
      const tool = (i, name) => requests[i].tools.find(t => t.function.name === name)?.function;
      for (const i of [0, 2]) {
        expect(!!tool(i, 'derive_camera_view').parameters.properties.first_frame).toBe(videoSupported);
        expect(!!tool(i, 'generate_video')).toBe(videoSupported);
        for (const name of ['generate_image', 'generate_character_views', 'generate_keyframe_candidates']) {
          expect(tool(i, name)).toBeDefined();
        }
      }
    }
  } finally {
    server.kill();
    provider.close();
    await rm(root, {recursive: true, force: true});
  }
}, 35000);

it('maps the configured chat model to a Pi provider', async () => {
  const {piModelConfig} = await import('./server-lib.mjs');
  const openai = piModelConfig({provider: 'openai', model: 'gpt-5.5', baseUrl: 'https://example.test/v1', apiKey: 'k'});
  expect(openai).toMatchObject({providerId: 'vimax', apiKey: 'k', thinkingLevel: 'off',
    provider: {api: 'openai-completions', baseUrl: 'https://example.test/v1', models: [{id: 'gpt-5.5', reasoning: false}]}});
  const bedrock = piModelConfig({provider: 'bedrock', family: 'anthropic', model: 'us.anthropic.claude-sonnet-5-6', region: 'eu-west-1', effort: 'high'});
  expect(bedrock).toMatchObject({providerId: 'amazon-bedrock', thinkingLevel: 'high', provider: {
    api: 'bedrock-converse-stream', baseUrl: 'https://bedrock-runtime.eu-west-1.amazonaws.com',
    models: [{id: 'us.anthropic.claude-sonnet-5-6', reasoning: true, input: ['text', 'image']}]}});
  expect(bedrock.apiKey).toBeUndefined();
  expect(piModelConfig({provider: 'bedrock', family: 'anthropic', model: 'm', region: 'r'}).thinkingLevel).not.toBe('off');
  const {piBedrockEnv} = await import('./server-lib.mjs');
  expect(piBedrockEnv({}, 'eu-west-1')).toEqual({AWS_REGION: 'eu-west-1', AWS_PROFILE: 'default'});
  expect(piBedrockEnv({AWS_PROFILE: 'work'}, 'eu-west-1')).toEqual({AWS_REGION: 'eu-west-1'});
  expect(piBedrockEnv({AWS_ACCESS_KEY_ID: 'id'}, 'eu-west-1')).toHaveProperty('AWS_PROFILE', 'default');
  expect(piBedrockEnv({AWS_CONTAINER_CREDENTIALS_RELATIVE_URI: '/creds'}, 'eu-west-1')).toEqual({AWS_REGION: 'eu-west-1'});
  // GPT on Bedrock stays on the OpenAI-compatible route with the token Python sends.
  expect(piModelConfig({provider: 'bedrock', family: 'openai', model: 'us.openai.gpt-5.5', baseUrl: 'https://x.test/openai/v1', apiKey: 't'}))
    .toMatchObject({providerId: 'vimax', apiKey: 't', thinkingLevel: 'off', provider: {api: 'openai-completions', models: [{reasoning: false}]}});
  const astra = piModelConfig({provider: 'bedrock', family: 'openai', model: 'global.openai.gpt-6.3-astra', baseUrl: 'https://x.test/openai/v1',
    apiKey: 't', responses: true, effort: 'xhigh', maxTokens: 16384});
  expect(astra).toMatchObject({providerId: 'vimax', apiKey: 't', thinkingLevel: 'xhigh', provider: {
    api: 'openai-responses', baseUrl: 'https://x.test/openai/v1',
    models: [{id: 'global.openai.gpt-6.3-astra', reasoning: true, contextWindow: 1050000, maxTokens: 16384, thinkingLevelMap: {xhigh: 'xhigh', max: 'max'}}]}});
});

it.runIf(piAvailable)('sends Astra through /responses and replays reasoning with parallel calls', async () => {
  const requests = [];
  const reasoning = {type: 'reasoning', id: 'rs_1', summary: [], encrypted_content: 'opaque-1'};
  const call = (id, x) => ({type: 'function_call', id: 'fc_' + id, call_id: id, name: 'ping', arguments: JSON.stringify({x}), status: 'completed'});
  const reply = {type: 'message', id: 'msg_1', role: 'assistant', status: 'completed', content: [{type: 'output_text', text: 'pong', annotations: []}]};
  const endpoint = createServer(async (req, res) => {
    let body = '';
    for await (const chunk of req) body += chunk;
    requests.push({url: req.url, body: JSON.parse(body)});
    const output = requests.length === 1 ? [reasoning, call('a', 1), call('b', 2)] : [reply];
    const response = {id: 'resp_' + requests.length, object: 'response', created_at: 1, model: 'm', status: 'in_progress', output: []};
    let sequence = 0;
    const send = (type, data) => res.write(`event: ${type}\ndata: ${JSON.stringify({type, sequence_number: sequence++, ...data})}\n\n`);
    res.writeHead(200, {'Content-Type': 'text/event-stream'});
    send('response.created', {response});
    output.forEach((item, output_index) => {
      send('response.output_item.added', {output_index, item});
      send('response.output_item.done', {output_index, item});
    });
    send('response.completed', {response: {...response, status: 'completed', output, usage: {input_tokens: 1, output_tokens: 1, total_tokens: 2,
      input_tokens_details: {cached_tokens: 0}, output_tokens_details: {reasoning_tokens: 1}}}});
    res.end();
  });
  endpoint.listen(0, '127.0.0.1');
  await once(endpoint, 'listening');
  const temp = await mkdtemp(path.join(os.tmpdir(), 'vimax-pi-astra-'));
  try {
    const {piModelConfig} = await import('./server-lib.mjs');
    const {createAgentSession, DefaultResourceLoader, ModelRuntime, SessionManager, SettingsManager} = await import('@earendil-works/pi-coding-agent');
    const pi = piModelConfig({provider: 'bedrock', family: 'openai', model: 'global.openai.gpt-6.3-astra', apiKey: 'token',
      baseUrl: `http://127.0.0.1:${endpoint.address().port}/openai/v1`, responses: true, effort: 'max', maxTokens: 16384});
    const modelRuntime = await ModelRuntime.create({authPath: path.join(temp, 'auth.json'), modelsPath: null, modelsStorePath: path.join(temp, 'models')});
    modelRuntime.registerProvider(pi.providerId, pi.provider);
    await modelRuntime.setRuntimeApiKey(pi.providerId, pi.apiKey);
    const settingsManager = SettingsManager.inMemory({retry: {enabled: false}, compaction: {enabled: false}});
    const resourceLoader = new DefaultResourceLoader({cwd: temp, agentDir: temp, settingsManager, noExtensions: true, noSkills: true,
      noContextFiles: true, noPromptTemplates: true, noThemes: true, systemPrompt: 'Be brief.'});
    await resourceLoader.reload();
    const ping = {name: 'ping', label: 'ping', description: 'Ping', parameters: {type: 'object', properties: {x: {type: 'integer'}}},
      execute: async (id, args) => ({content: [{type: 'text', text: 'ok' + args.x}], details: {}})};
    const {session} = await createAgentSession({cwd: temp, agentDir: temp, modelRuntime, model: modelRuntime.getModel(pi.providerId, 'global.openai.gpt-6.3-astra'),
      sessionManager: SessionManager.inMemory(temp), settingsManager, resourceLoader, thinkingLevel: pi.thinkingLevel, noTools: 'builtin', customTools: [ping]});
    await session.prompt('Ping twice');
    expect(requests.map(r => r.url)).toEqual(['/openai/v1/responses', '/openai/v1/responses']);
    for (const {body} of requests) {
      expect(body).toMatchObject({store: false, max_output_tokens: 16384, reasoning: {effort: 'max'}, include: ['reasoning.encrypted_content']});
      expect(body).not.toHaveProperty('reasoning_effort');
    }
    const first = requests[0].body.input, second = requests[1].body.input;
    expect(second.slice(0, first.length)).toEqual(first);
    expect(second.slice(first.length)).toEqual([reasoning, call('a', 1), call('b', 2),
      {type: 'function_call_output', call_id: 'a', output: 'ok1'}, {type: 'function_call_output', call_id: 'b', output: 'ok2'}]);
  } finally {
    endpoint.close();
    await rm(temp, {recursive: true, force: true});
  }
}, 35000);

it.runIf(piAvailable)('sends Claude on Bedrock through bedrock-runtime with AWS credentials', async () => {
  const requests = [];
  const bedrock = createServer(async (req, res) => {
    let body = '';
    for await (const chunk of req) body += chunk;
    requests.push({url: req.url, authorization: req.headers.authorization, body: JSON.parse(body)});
    res.writeHead(400, {'Content-Type': 'application/json', 'x-amzn-ErrorType': 'ValidationException'});
    res.end(JSON.stringify({message: 'fake endpoint'}));
  });
  bedrock.listen(0, '127.0.0.1');
  await once(bedrock, 'listening');
  const root = await mkdtemp(path.join(os.tmpdir(), 'vimax-pi-bedrock-'));
  const {AWS_PROFILE, AWS_SESSION_TOKEN, AWS_BEARER_TOKEN_BEDROCK, VIMAX_LLM_API_KEY, VIMAX_API_KEY, ...env} = process.env;
  const server = spawn(process.execPath, [path.join(path.dirname(fileURLToPath(import.meta.url)), 'server.mjs')], {
    env: {...env, VIMAX_WORKSPACE_ROOT: root, VIMAX_WEB_PORT: '0', VIMAX_WEB_HOST: '127.0.0.1', PYTHONPATH: '',
      VIMAX_PYTHON_CMD: process.env.VIMAX_PYTHON_CMD || 'python3',
      VIMAX_LLM_MODEL_PROVIDER: 'bedrock', VIMAX_LLM_MODEL: 'us.anthropic.claude-sonnet-5-6',
      VIMAX_LLM_REGION: 'eu-west-1', VIMAX_LLM_EFFORT: 'max',
      AWS_ENDPOINT_URL_BEDROCK_RUNTIME: 'http://127.0.0.1:' + bedrock.address().port, AWS_BEDROCK_FORCE_HTTP1: '1',
      AWS_ACCESS_KEY_ID: 'AKIDTESTONLY', AWS_SECRET_ACCESS_KEY: 'test-only'},
  });
  try {
    const [line] = await once(server.stdout, 'data');
    const url = String(line).trim().split(' ').at(-1);
    const post = (route, body) => fetch(url + '/api/' + route, {method: 'POST',
      headers: {'content-type': 'application/json'}, body: JSON.stringify(body)});
    const {sessionId} = await (await post('agent/start', {mode: 'experimental', newSession: true})).json();
    expect((await post('messages', {sessionId, mode: 'experimental', policy: {mentions: [], share: false}, text: 'Write the script'})).status).toBe(202);
    await expect.poll(() => requests.length, {timeout: 15000}).toBeGreaterThan(0);
    const [{url: route, authorization, body}] = requests;
    expect(route).toBe('/model/' + encodeURIComponent('us.anthropic.claude-sonnet-5-6') + '/converse-stream');
    expect(authorization).toMatch(/^AWS4-HMAC-SHA256 Credential=AKIDTESTONLY\/\d+\/eu-west-1\/bedrock\//);
    expect(body.additionalModelRequestFields.thinking.type).not.toBe('disabled');
    expect(body.additionalModelRequestFields.output_config).toEqual({effort: 'max'});
    expect(body.inferenceConfig).not.toHaveProperty('temperature');
    expect(body.inferenceConfig).not.toHaveProperty('topP');
    expect(body.toolConfig.toolChoice ?? {auto: {}}).toEqual({auto: {}});
  } finally {
    server.kill();
    bedrock.close();
    await rm(root, {recursive: true, force: true});
  }
}, 35000);
