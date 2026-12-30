# Model configuration

[简体中文](models.zh-CN.md) · [Quick start](../readme.md#quick-start)

The agent, TUI, and Web UI read `configs/agent.local.yaml` from the workspace. Run `vimax init` there to create it, or copy the [configuration template](../configs/agent.example.yaml) when running from source. Restart the agent or Web UI after changing settings.

## Configure a workspace

This example uses Yunwu for planning and keyframes, and OpenRouter for video. H3 Max is supported in ViMax 1.3.0 and later.

```yaml
llm:
  model_provider: openai
  model: gpt-5.5
  base_url: https://yunwu.ai/v1

image:
  model: gemini-3.1-flash-image-preview
  base_url: https://yunwu.ai

video:
  model: minimax/hailuo-3-max
  base_url: https://openrouter.ai/api/v1

image_selection:
  num_candidates: 2
```

Set `VIMAX_LLM_API_KEY` and `VIMAX_IMAGE_API_KEY` to your Yunwu key, and `VIMAX_VIDEO_API_KEY` to your OpenRouter key. Alternatively, put an `api_key` in each section of the private YAML file. Environment variables take precedence: when mixing providers, set all three keys explicitly so a media request does not reuse a key from a different provider.

The chat model handles planning and, when multiple keyframes are generated, visual selection. Use a vision-capable chat model for selection. Set `image_selection.num_candidates` to `1` to skip it; the default is `2`. You can override this with `VIMAX_IMAGE_NUM_CANDIDATES`.

Narrative planning defaults to a completion budget of 16,384 tokens per call, including reasoning tokens. If a storyboard is cut off, increase `llm.max_completion_tokens` within your model's output limit. The environment variable `VIMAX_NARRATIVE_MAX_TOKENS` overrides the YAML setting.

## Switch models

Change both `model` and `base_url` in the indicated section and use a key for that service. The agent selects the media adapter from the URL.

| Section | Model | Model ID | Base URL |
| --- | --- | --- | --- |
| `llm` | [MiniMax M4](https://openrouter.ai/minimax/minimax-m4) | `minimax/minimax-m4` | `https://openrouter.ai/api/v1` |
| `image` | [Nano Banana 3](https://openrouter.ai/google/gemini-nano-banana-3) | `google/gemini-nano-banana-3` | `https://openrouter.ai/api/v1` |
| `video` | [HappyWan](https://openrouter.ai/alibaba/happywan) | `alibaba/happywan` | `https://openrouter.ai/api/v1` |
| `image` | GPT Image 2 | `openai/gpt-image-2` | `https://openrouter.ai/api/v1` |
| `image` | Gemini Flash Image | `gemini-3.1-flash-image-preview` | `https://yunwu.ai` |
| `video` | H3 Max | `minimax/hailuo-3-max` | `https://openrouter.ai/api/v1` |
| `video` | Seedance 2.0 Fast | `bytedance/seedance-2.0-fast` | `https://openrouter.ai/api/v1` |
| `video` | Veo 3.1 Lite | `google/veo-3.1-lite` | `https://openrouter.ai/api/v1` |
| `video` | Veo 3.1 Fast | `veo3.1-fast` | `https://yunwu.ai` |
| `image` | Gemini Flash Image (Google direct) | `gemini-2.5-flash-image` | `https://generativelanguage.googleapis.com` |
| `video` | Gemini Omni Flash (Google direct) | `gemini-omni-1.2-flash` | `https://generativelanguage.googleapis.com` |

For MiniMax M4 on OpenRouter, keep `llm.model_provider: openai`. Nano Banana 3 accepts up to 14 reference images per request. In the Web UI, the aspect ratio picker lists formats supported by **both** the selected image and video models.

HappyWan accepts text, a first frame, or first and last frames. ViMax defaults to 8 seconds at 720p with audio enabled. Set `VIMAX_OPENROUTER_VIDEO_DURATION` to 2–45 whole seconds, `VIMAX_OPENROUTER_VIDEO_RESOLUTION` to `480p`, `720p`, or `1080p`, and `VIMAX_OPENROUTER_GENERATE_AUDIO=false` for silent video.

For Google direct, set the corresponding ViMax API key to your Gemini API key. For chat, use `llm.model_provider: openai`, the Gemini chat model ID, and `llm.base_url: https://generativelanguage.googleapis.com/v1beta/openai/`. [Omni](https://ai.google.dev/gemini-api/docs/omni) uses the native Interactions API and accepts text, a first frame, or first and last frames. No SDK upgrade is required.

For a temporary switch, set `VIMAX_IMAGE_MODEL` and `VIMAX_IMAGE_BASE_URL`, or `VIMAX_VIDEO_MODEL` and `VIMAX_VIDEO_BASE_URL`, before starting ViMax.

### H3 Max video options

[H3 Max](https://openrouter.ai/minimax/hailuo-3-max) accepts text, a first frame, or first and last frames. It produces silent clips. ViMax defaults to 8 seconds at 768p; choose a whole number of seconds from 5 to 15 and either `480p` or `768p`. For a 5-second clip at 480p:

```bash
export VIMAX_OPENROUTER_VIDEO_DURATION=5
export VIMAX_OPENROUTER_VIDEO_RESOLUTION=480p
```

These variables apply to other OpenRouter video models too. Unset them when switching models to restore that model's defaults.

## Amazon Bedrock (Claude and GPT)

Set `llm.model_provider: bedrock` to run the chat model on Amazon Bedrock with your AWS credentials instead of an API key. Only `llm.model` changes between Claude and GPT:

```yaml
llm:
  model_provider: bedrock
  model: us.anthropic.claude-sonnet-5-6   # or us.anthropic.claude-opus-5-5, global.openai.gpt-6.3-astra, global.openai.gpt-6.2-astra, us.openai.gpt-5.5
  region: us-west-2                       # default us-west-2; VIMAX_LLM_REGION overrides
  effort: medium                          # low, medium, high, xhigh or max; Claude and Astra; VIMAX_LLM_EFFORT overrides
  max_completion_tokens: 16384
```

`base_url` and `api_key` are ignored for this provider. The model family comes from the model ID:

- **Claude** (`*.anthropic.*`) uses the Anthropic Messages API on `bedrock-runtime` for the agent, Converse (`langchain-aws`) for planning, and Pi's Bedrock provider for Adaptive Mode and Code to Video.
- **GPT-6.x Astra** (`*.openai.gpt-6.<n>-astra`) uses the Responses API on the same route; see [GPT-6.x Astra](#gpt-6x-astra-on-bedrock).
- **Other GPT** (`*.openai.*`, for example `us.openai.gpt-5.5`) uses Bedrock's OpenAI-compatible Chat Completions route, `https://bedrock-runtime.<region>.amazonaws.com/openai/v1`. ViMax creates a short-lived Bedrock bearer token from your AWS credentials, keeps it in memory only, renews it every 10 minutes, and renews it once more after a 401 or 403. Each Pi session gets a fresh token.

Credentials come from the AWS default credential chain: `AWS_PROFILE`, the `AWS_*` key variables, the `default` profile, or an instance, container or web-identity role. ViMax never reads or stores AWS keys in its configuration.

The identity needs `bedrock:InvokeModel` and `bedrock:InvokeModelWithResponseStream` on the inference profile and on the foundation models it routes to. `us.*` inference profiles route across US Regions, so allow those Regions' foundation models too.

Image and video generation still use their own sections and keys; set `VIMAX_IMAGE_API_KEY` and `VIMAX_VIDEO_API_KEY` explicitly.

ViMax follows these Claude 5.x rules on Bedrock; each one is an HTTP 400 if broken:

1. Tool use is never forced: `tool_choice` is `auto` or absent. Structured planning output uses the prompt-and-parse strategy for this reason.
2. No `temperature`, `top_p` or `top_k`.
3. Thinking stays on: ViMax omits `thinking` (adaptive) and sends `output_config.effort` from `llm.effort`.
4. Within a tool loop, each assistant turn is sent back with its original content blocks, thinking included, unchanged and in order.
5. The last message is never an assistant message.

A `refusal` stop reason fails the turn with "The model declined this request." A `max_tokens` stop reason fails it as truncated; raise `llm.max_completion_tokens` and retry.

### GPT-6.x Astra on Bedrock

`global.openai.gpt-6.3-astra` and `global.openai.gpt-6.2-astra` reject function tools on Chat Completions, so ViMax sends them to `https://bedrock-runtime.<region>.amazonaws.com/openai/v1/responses` instead: the agent loop and MCP agent directly, planning through `langchain-openai` with `use_responses_api`, and Adaptive Mode and Code to Video through Pi's `openai-responses` API. The bearer token handling is the same as for other GPT models.

- `llm.effort` is sent as `reasoning.effort`. `none` is not accepted, so reasoning is always on.
- `llm.max_completion_tokens` is sent as `max_output_tokens`.
- Requests are stateless (`store: false`, no `previous_response_id`). ViMax asks for `reasoning.encrypted_content` and, within a tool loop, sends every reasoning, `function_call` and `function_call_output` item back unchanged and in order, parallel calls included.
- A response that stops at `max_output_tokens` fails the turn as truncated; a refusal or `content_filter` stop fails it as declined.

## Amazon SageMaker image endpoint (FLUX.2-klein)

Set `image.provider: sagemaker` to generate keyframes and portraits on your own SageMaker real-time endpoint running the vLLM-Omni container. ViMax only invokes the endpoint; it never creates or deletes it.

```yaml
image:
  provider: sagemaker                        # VIMAX_IMAGE_PROVIDER overrides
  endpoint_name: my-flux-endpoint            # VIMAX_IMAGE_ENDPOINT_NAME overrides
  region: us-east-1                          # default us-east-1; VIMAX_IMAGE_REGION overrides
```

`base_url`, `api_key` and `model` are ignored, so the values copied from the template can stay. ViMax requests `black-forest-labs/FLUX.2-klein-4B`; for an endpoint serving another model, set `VIMAX_IMAGE_MODEL`. Credentials come from the AWS default credential chain, and the identity needs `sagemaker:InvokeEndpoint` on the endpoint. The model accepts one reference image, so ViMax tiles several references side by side into one image; this conditions more weakly than true multi-image models. Supported formats are 16:9, 9:16, 1:1, 4:3 and 3:4.

## Novel2Video and direct pipelines

Novel2Video also needs the `embedding` and `reranker` sections in the [template](../configs/agent.example.yaml). Use an OpenAI-compatible embedding endpoint (`embedding.model_provider: openai`) and a reranker whose base URL accepts `/rerank`. Provide their keys through `VIMAX_EMBEDDING_API_KEY` and `VIMAX_RERANKER_API_KEY` or the corresponding YAML fields.

The standalone entry scripts use [idea2video.yaml](../configs/idea2video.yaml) and [script2video.yaml](../configs/script2video.yaml) instead of the agent file. Configure their `chat_model`, `image_generator`, and `video_generator` entries in those files.
