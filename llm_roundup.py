"""Optional direct commercial VLM second pass (zero extra dependencies: stdlib urllib + json + base64).

Invoked lazily from picker.py via `--llm gemini|claude|openai` after a local picker run:
  uv run picker.py "<folder>" --llm gemini [--llm-brief "best travel shots"] [--yes]

Reads the numbered contact sheets and manifest.tsv produced by picker.agent_pack(), estimates exact
tokens and approximate USD cost BEFORE making any API call, processes day-by-day in safe chunks,
sanitizes the JSON response against hallucinations/rejections, and applies changes via picker.apply_edits().
"""
import base64
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

# Default models and conservative input-token pricing (USD per 1M input tokens) for cost guards.
DEFAULTS = {
    'gemini': ('gemini-2.5-flash', 0.30, ('GEMINI_API_KEY', 'GOOGLE_API_KEY')),
    'claude': ('claude-sonnet-4-5', 3.00, ('ANTHROPIC_API_KEY',)),
    'openai': ('gpt-4.1-mini', 0.40, ('OPENAI_API_KEY',)),
}

SYSTEM_PROMPT = """You are a senior photo editor doing a fast second pass over a photographer's pre-culled contact sheets.
Local CV/VLM models already filtered blur, junk, and bursts, but they systematically:
- UNDER-PICK: group shots, laughter/joyful candid moments, kids, stage/action, establishing venue/signage shots.
- OVER-PICK: repetitive frames of the exact same subject/pose from one session.
- HALLUCINATE in captions: invented years, brands, place names, or character names not visible in the frame.

Contact sheet tiles are labelled with integer photo `id` (yellow `#rank` = currently picked; white = bench/alternate).
Return ONLY a single valid JSON object (no markdown fences) with optional keys:
{
  "drop": [int_ids_to_drop_from_picks],
  "add": [int_ids_to_add_from_bench],
  "swap": {"old_pick_id": new_alt_id},
  "captions": {"id": "plain specific caption <= 10 words, no invented facts"},
  "keywords": {"id": ["kw1", "kw2"]},
  "order": [top_standout_ids_to_place_first],
  "notes": "brief 1-2 sentence summary of changes"
}
Rules:
- Never drop photos with rated >= 4 unless clearly flawed.
- Only use integer IDs that appear in the manifest or sheet tiles.
- Every added photo should get a short, factual caption (<= 10 words) in "captions".
"""


def _api_key(provider):
    _, _, env_names = DEFAULTS[provider]
    for name in env_names:
        val = os.environ.get(name, '').strip()
        if val:
            return val
    raise SystemExit(f'Missing API key for --llm {provider}: set {" or ".join(env_names)}.')


def estimate_cost_usd(provider, est_tokens):
    _, usd_per_m, _ = DEFAULTS[provider]
    return (est_tokens / 1_000_000.0) * usd_per_m + 0.01


def _b64_jpeg(path):
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode('ascii')


def _safe_url(url):
    p = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((p.scheme, p.netloc, p.path, '', ''))


def _post_json(url, payload, headers, timeout=180):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json', **headers}, method='POST')
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode('utf-8'))
    except urllib.error.HTTPError as e:
        body = e.read().decode('utf-8', errors='replace')[:400]
        raise RuntimeError(f'HTTP {e.code} from {_safe_url(url)}: {body}') from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise RuntimeError(f'Network error calling {_safe_url(url)}: {e}') from e


def call_vlm(provider, model, api_key, text_prompt, sheet_paths):
    """Send text + JPEG contact sheets to Gemini, Claude, or OpenAI and return raw text response."""
    if provider == 'gemini':
        parts = [{'text': text_prompt}]
        for sp in sheet_paths:
            parts.append({'text': f'Sheet: {os.path.basename(sp)}'})
            parts.append({'inline_data': {'mime_type': 'image/jpeg', 'data': _b64_jpeg(sp)}})
        # Pass API key in header (never query string) so it cannot leak into logs/tracebacks.
        url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'
        body = {
            'systemInstruction': {'parts': [{'text': SYSTEM_PROMPT}]},
            'contents': [{'role': 'user', 'parts': parts}],
            'generationConfig': {'temperature': 0.2, 'responseMimeType': 'application/json'},
        }
        res = _post_json(url, body, {'x-goog-api-key': api_key})
        cands = res.get('candidates') or []
        if not cands or 'content' not in cands[0]:
            reason = cands[0].get('finishReason') if cands else res.get('promptFeedback')
            raise RuntimeError(f'Gemini returned no content (reason: {reason})')
        return ''.join(p.get('text', '') for p in cands[0]['content'].get('parts', []))

    if provider == 'claude':
        content = [{'type': 'text', 'text': text_prompt}]
        for sp in sheet_paths:
            content.append({'type': 'text', 'text': f'Sheet: {os.path.basename(sp)}'})
            content.append({'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/jpeg', 'data': _b64_jpeg(sp)}})
        body = {
            'model': model, 'max_tokens': 4096, 'temperature': 0.2,
            'system': SYSTEM_PROMPT, 'messages': [{'role': 'user', 'content': content}],
        }
        res = _post_json('https://api.anthropic.com/v1/messages', body,
                         {'x-api-key': api_key, 'anthropic-version': '2023-06-01'})
        text = ''.join(b.get('text', '') for b in res.get('content', []) if b.get('type') == 'text')
        if not text:
            raise RuntimeError(f'Claude returned empty content (stop_reason: {res.get("stop_reason")})')
        return text

    if provider == 'openai':
        content = [{'type': 'text', 'text': text_prompt}]
        for sp in sheet_paths:
            content.append({'type': 'text', 'text': f'Sheet: {os.path.basename(sp)}'})
            content.append({'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{_b64_jpeg(sp)}', 'detail': 'high'}})
        body = {
            'model': model, 'temperature': 0.2, 'response_format': {'type': 'json_object'},
            'messages': [{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': content}],
        }
        res = _post_json('https://api.openai.com/v1/chat/completions', body,
                         {'Authorization': f'Bearer {api_key}'})
        choices = res.get('choices') or []
        msg = choices[0].get('message', {}) if choices else {}
        text = msg.get('content')
        if not text:
            raise RuntimeError(f'OpenAI returned no content (refusal: {msg.get("refusal")})')
        return text

    raise ValueError(f'Unknown provider: {provider}')


def parse_json_response(raw):
    """Extract the first valid JSON object even if wrapped in markdown fences or trailing prose."""
    s = (raw or '').strip()
    if s.startswith('```'):
        s = re.sub(r'^```(?:json)?\s*|\s*```$', '', s, flags=re.S).strip()
    dec = json.JSONDecoder()
    idx = 0
    while (pos := s.find('{', idx)) != -1:
        try:
            obj, _ = dec.raw_decode(s, pos)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        idx = pos + 1
    raise ValueError(f'LLM response did not contain a JSON object: {s[:200]}')


def sanitize_edits(merged, photos, rejected_fn):
    """Drop invalid/out-of-range/rejected IDs and guard against accidental mass-drop hallucinations."""
    n = len(photos)
    is_kept = lambda i: bool(photos[i].get('pick')) and not rejected_fn(photos[i])

    def to_id(x):
        if isinstance(x, bool):
            return None
        try:
            v = int(x)
            return v if 0 <= v < n else None
        except (ValueError, TypeError):
            return None

    def clean_list(xs):
        out = []
        for x in xs or []:
            v = to_id(x)
            if v is not None and v not in out:
                out.append(v)
        return out

    drop = [i for i in clean_list(merged.get('drop')) if is_kept(i)]
    add = [i for i in clean_list(merged.get('add')) if not rejected_fn(photos[i]) and not is_kept(i)]
    swap, used_targets = {}, set()
    raw_swap = merged.get('swap') or {}
    items = raw_swap.items() if isinstance(raw_swap, dict) else raw_swap
    for k, v in items:
        oi, ni = to_id(k), to_id(v)
        if (oi is not None and ni is not None and oi != ni
                and is_kept(oi) and not rejected_fn(photos[ni]) and ni not in used_targets):
            swap[str(oi)] = ni
            used_targets.add(ni)

    # Resolve drop/add/swap conflicts conservatively.
    drop_set = set(drop) - set(add) - {int(k) for k in swap}
    add = [i for i in add if i not in drop_set and i not in used_targets]

    # Safety guard: if an LLM hallucinates dropping >50% of picks without adding replacements, abort.
    cur_picks = sum(1 for i in range(n) if is_kept(i))
    if cur_picks >= 6 and len(drop_set) > max(cur_picks // 2, len(add) + 4):
        raise RuntimeError(f'Safety guard: LLM proposed dropping {len(drop_set)}/{cur_picks} picks '
                           f'(with only {len(add)} adds); aborting to protect your selection.')

    captions = {}
    for k, v in (merged.get('captions') or {}).items():
        i = to_id(k)
        if i is not None and not rejected_fn(photos[i]) and isinstance(v, str) and v.strip():
            captions[str(i)] = v.strip()
    keywords = {}
    for k, v in (merged.get('keywords') or {}).items():
        i = to_id(k)
        if i is not None and not rejected_fn(photos[i]) and isinstance(v, list):
            kws = [str(w).strip().lower() for w in v if str(w).strip()][:8]
            if kws:
                keywords[str(i)] = kws
    order = clean_list(merged.get('order'))
    return dict(drop=sorted(drop_set), add=add, swap=swap, captions=captions, keywords=keywords, order=order)


def _group_sheets_by_day(sheets):
    """Group picks (first) + bench sheets by day, plus a dedicated batch for close-call ties sheets."""
    groups = {}
    ties = []
    for sp in sheets:
        bn = os.path.basename(sp)
        if bn.startswith('ties-'):
            ties.append(sp)
            continue
        m = re.search(r'-d(\d+)-', bn)
        key = int(m.group(1)) if m else 1
        groups.setdefault(key, []).append(sp)
    batches = []
    for day in sorted(groups):
        # Always send picks sheets before bench sheets so the model sees current picks first.
        day_sheets = sorted(groups[day], key=lambda p: (0 if os.path.basename(p).startswith('picks-') else 1, os.path.basename(p)))
        for i in range(0, len(day_sheets), 10):
            batches.append((day, day_sheets[i:i + 10]))
    for i in range(0, len(ties), 8):
        batches.append(('ties', sorted(ties)[i:i + 8]))
    return batches


def run(out_dir, provider='gemini', model=None, brief='', max_bench=150, max_cost=2.0, yes=False, tag_originals=True):
    import picker as P

    api_key = _api_key(provider)
    model_name = model or DEFAULTS[provider][0]
    pack = P.agent_pack(out_dir, max_bench=max_bench)
    est_usd = estimate_cost_usd(provider, pack['est_tokens'])
    P.log(f'LLM pass ({provider}/{model_name}): {len(pack["sheets"])} sheets, '
          f'~{pack["est_tokens"] / 1000:.0f}k tokens (~${est_usd:.2f} est.)')
    if est_usd > max_cost:
        raise SystemExit(f'Estimated cost ${est_usd:.2f} exceeds --llm-max-cost ${max_cost:.2f}. '
                         f'Lower --sheets-max-bench or raise --llm-max-cost.')
    if not yes:
        if not sys.stdin.isatty():
            raise SystemExit('Non-interactive shell: pass --yes to confirm the commercial LLM API call.')
        ans = input(f'Send {len(pack["sheets"])} contact sheets to {provider}/{model_name} (~${est_usd:.2f})? [y/N] ')
        if ans.strip().lower()[:1] != 'y':
            print('Cancelled.')
            return

    manifest_path = os.path.join(pack['dir'], 'manifest.tsv')
    manifest_lines = open(manifest_path, encoding='utf-8').read().splitlines()
    header, body_lines = manifest_lines[0], manifest_lines[1:]
    batches = _group_sheets_by_day(pack['sheets'])

    merged = dict(drop=[], add=[], swap={}, captions={}, keywords={}, order=[])
    notes, errors = [], []
    for idx, (day, chunk_sheets) in enumerate(batches, 1):
        if day == 'ties':
            day_rows = [l for l in body_lines if l.split('\t')[11]]  # scenes that have burst alternates
            label = 'Burst tie-breaks'
        else:
            day_rows = [l for l in body_lines if l.split('\t')[1] == str(day)]
            label = f'Day {day}'
        prompt = (
            f'{label} (batch {idx}/{len(batches)}). '
            + (f'Photographer brief: {brief}\n' if brief else 'Brief: appealing, varied keepers worth sharing.\n')
            + ('Focus on choosing the best frame in each close-call burst using "swap".\n' if day == 'ties' else '')
            + 'Manifest:\n' + header + '\n' + '\n'.join(day_rows)
        )
        P.log(f'  calling {provider}/{model_name} on {label} ({len(chunk_sheets)} sheets)...')
        try:
            raw = call_vlm(provider, model_name, api_key, prompt, chunk_sheets)
            parsed = parse_json_response(raw)
        except Exception as e:
            P.log(f'  warning: batch {idx} ({label}) failed ({e}); keeping prior batches')
            errors.append(f'{label}: {e}')
            continue
        merged['drop'].extend(parsed.get('drop') or [])
        merged['add'].extend(parsed.get('add') or [])
        merged['order'].extend(parsed.get('order') or [])
        if isinstance(parsed.get('swap'), dict):
            merged['swap'].update(parsed['swap'])
        if isinstance(parsed.get('captions'), dict):
            merged['captions'].update(parsed['captions'])
        if isinstance(parsed.get('keywords'), dict):
            merged['keywords'].update(parsed['keywords'])
        if parsed.get('notes'):
            notes.append(f'{label}: {parsed["notes"]}')

    if len(errors) == len(batches) and batches:
        raise SystemExit(f'All LLM batches failed (first error: {errors[0]})')

    state = P.load_state(out_dir)
    clean = sanitize_edits(merged, state['photos'], P.rejected)
    edits_path = os.path.join(pack['dir'], 'edits.json')
    with open(edits_path, 'w', encoding='utf-8') as f:
        json.dump(clean, f, ensure_ascii=False, indent=2)
    P.apply_edits(out_dir, edits_path, tag_originals=tag_originals)
    for line in notes:
        print(' ', line)
