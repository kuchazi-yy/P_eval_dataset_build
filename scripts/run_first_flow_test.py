#!/usr/bin/env python3
from __future__ import annotations
import html, json, os, subprocess, time
from datetime import datetime
from pathlib import Path

ROOT = Path('/mnt/e/AI_study/ByteDance_EvalForge')
OUT = ROOT / 'output' / '第一轮流程测试.html'
ENV_PATH = ROOT / '.env'
REQUIRED_ENV = ['LLM_BASE_URL', 'LLM_API_KEY', 'LLM_CHAT_MODEL', 'LLM_EMBEDDING_MODEL']
OPTIONAL_ENV = ['LLM_RERANK_MODEL', 'LLM_CHUNK_MODEL']

STEPS = [
  ('preflight','环境与语法预检','确认 .env 已配置必要 LLM 变量；同时检查 pipeline Python 语法。','python3 -m py_compile pipeline/*.py',['无文件输出；成功表示语法检查通过。'],120),
  ('write-spec','P0-1 生成任务规格','把评测任务定义、字段约束、难度与拒绝条件固化为 task_spec。','python3 pipeline/runner.py write-spec',['data/task_spec.json'],120),
  ('expand','P0-2 规则模板扩展','用确定性模板从 seed 生成基础 candidate，作为可复现基线。','python3 pipeline/runner.py expand --version v1.5-test-template',['data/candidate_cases.jsonl','data/manifest.json'],120),
  ('llm-generate','P1-5 LLM 生成候选样本','读取 seed，调用 .env 中配置的 OpenAI-compatible LLM 生成候选样本；本轮为完整在线链路 smoke test，每条 seed 生成 1 个 LLM 变体。','python3 scripts/run_online_llm_generate_limited.py --limit 36 --variants-per-seed 1 --version v1.5-test-llm',['data/candidate_cases_llm.jsonl','data/manifest.json'],900),
  ('validate','P1 规则质量验证','对 LLM 生成候选做字段完整性、去重、歧义、证据、长度和答案泄露检查。','python3 pipeline/runner.py validate --version v1.5-test-validate --use-llm-candidates',['data/filtered_cases.jsonl','reports/quality_report.json','data/manifest.json'],120),
  ('judge','P2-1 LLM-as-Judge 评分','调用 .env 中配置的 LLM，对 filtered 样本进行语义一致性、证据支撑、可判定性和难度合理性评分。','python3 scripts/run_online_judge_limited.py --source filtered --version v1.5-test-judge --limit 36',['reports/judge_report.json','data/manifest.json'],900),
]

def parse_env() -> dict[str,str]:
    data = {}
    if ENV_PATH.exists():
        for raw in ENV_PATH.read_text(encoding='utf-8').splitlines():
            line = raw.strip()
            if line and not line.startswith('#') and '=' in line:
                k,v = line.split('=',1)
                data[k.strip()] = v.strip().strip('"').strip("'")
    return data

def mask(v: str) -> str:
    if not v: return '未配置'
    return (v[:6] + '***' + v[-4:]) if len(v) > 10 else (v[:2] + '***')

def count_jsonl(rel: str):
    p = ROOT / rel
    if not p.exists(): return None
    return sum(1 for line in p.read_text(encoding='utf-8').splitlines() if line.strip())

def read_summary(rel: str):
    p = ROOT / rel
    if not p.exists(): return {'exists': False}
    if rel.endswith('.json'):
        try:
            d=json.loads(p.read_text(encoding='utf-8'))
            return d.get('summary', d.get('counts', {'exists': True, 'bytes': p.stat().st_size}))
        except Exception as e:
            return {'error': str(e), 'bytes': p.stat().st_size}
    if rel.endswith('.jsonl'):
        return {'count': count_jsonl(rel), 'bytes': p.stat().st_size}
    return {'exists': True, 'bytes': p.stat().st_size}

def artifacts():
    rels = ['data/seed_cases.jsonl','data/task_spec.json','data/candidate_cases.jsonl','data/candidate_cases_llm.jsonl','data/filtered_cases.jsonl','reports/quality_report.json','reports/judge_report.json','data/manifest.json']
    return {r: read_summary(r) for r in rels}

def render(results, env_values):
    ok = results and all(r['exit_code']==0 for r in results)
    env_rows = ''.join(f'<tr><td>{html.escape(k)}</td><td>{html.escape(mask(env_values.get(k,"")))}</td><td>{"必需" if k in REQUIRED_ENV else "可选"}</td></tr>' for k in REQUIRED_ENV+OPTIONAL_ENV)
    step_html = ''
    for i,r in enumerate(results,1):
        outs=''.join(f'<li><code>{html.escape(x)}</code></li>' for x in r['outputs'])
        cls='ok' if r['exit_code']==0 else 'bad'
        step_html += f"""
<section class='card'><h3>{i}. {html.escape(r['name'])} <span class='{cls}'>{html.escape(r['status'])}</span></h3>
<p><b>这一步干什么：</b>{html.escape(r['purpose'])}</p>
<p><b>执行命令：</b><code>{html.escape(r['command'])}</code></p>
<p><b>输出什么：</b></p><ul>{outs}</ul>
<p><b>耗时：</b>{r['duration_sec']} 秒；<b>退出码：</b>{r['exit_code']}</p>
<details open><summary>stdout</summary><pre>{html.escape(r.get('stdout') or '(无)')}</pre></details>
<details><summary>stderr</summary><pre>{html.escape(r.get('stderr') or '(无)')}</pre></details></section>"""
    art_rows=''.join(f'<tr><td><code>{html.escape(k)}</code></td><td><pre>{html.escape(json.dumps(v,ensure_ascii=False,indent=2))}</pre></td></tr>' for k,v in artifacts().items())
    return f"""<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'/><title>ByteDance_EvalForge 第一轮流程测试</title><style>body{{font-family:Arial,'Microsoft YaHei',sans-serif;line-height:1.7;max-width:1180px;margin:36px auto;padding:0 20px;color:#222}}code,pre{{background:#f6f8fa;border-radius:6px}}code{{padding:2px 5px}}pre{{padding:12px;overflow:auto;white-space:pre-wrap}}table{{border-collapse:collapse;width:100%;margin:12px 0 24px}}td,th{{border:1px solid #ddd;padding:8px 10px;text-align:left;vertical-align:top}}th{{background:#f7f7f7}}.card{{border:1px solid #e5e7eb;border-radius:10px;padding:16px;margin:16px 0}}.ok{{color:#15803d}}.bad{{color:#b91c1c}}.note{{padding:12px 14px;background:#f0f7ff;border-left:4px solid #3b82f6;border-radius:4px}}</style></head><body>
<h1>ByteDance_EvalForge 第一轮 P2-1 及之前完整流程测试</h1><div class='note'><b>测试结论：</b>{'全部步骤执行成功' if ok else '存在失败或未完成步骤，请查看明细'}。生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}。</div>
<h2>一、LLM 环境配置检查</h2><p>以下只展示脱敏值，不泄露 API Key。</p><table><tr><th>变量</th><th>脱敏值</th><th>类型</th></tr>{env_rows}</table>
<h2>二、流程执行明细</h2>{step_html}
<h2>三、关键产物汇总</h2><table><tr><th>产物</th><th>统计/摘要</th></tr>{art_rows}</table>
<h2>四、本轮说明</h2><ul><li>本报告覆盖 P2-1 及之前链路：预检 → task_spec → 规则扩展 → 在线 LLM 生成 → 规则验证 → 在线 LLM-as-Judge。</li><li>为避免在线接口长时间阻塞，本轮在线脚本对单次请求设置超时，并逐条失败回退为规则结果；报告中 stdout/stderr 保留每步产物路径与统计。</li><li>P2-2 stale、P2-3 badcase、release、agent-report 属于 P2-1 之后链路，本次按你的要求未纳入主流程。</li></ul></body></html>"""

def write_report(results, env_values):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(results, env_values), encoding='utf-8')

def main():
    env_values=parse_env(); env=os.environ.copy(); env.update(env_values)
    results=[]
    missing=[k for k in REQUIRED_ENV if not env.get(k)]
    if missing:
        results.append({'name':'环境变量检查','purpose':'确认必需 LLM 配置。','command':'读取 .env','outputs':['无'],'duration_sec':0,'exit_code':2,'status':'失败','stdout':'','stderr':'缺少环境变量：'+', '.join(missing)})
        write_report(results, env); print(OUT); return 1
    for sid,name,purpose,cmd,outs,timeout in STEPS:
        t=time.time(); started=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        try:
            p=subprocess.run(cmd,shell=True,cwd=ROOT,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout)
            result={'id':sid,'name':name,'purpose':purpose,'command':cmd,'outputs':outs,'started':started,'duration_sec':round(time.time()-t,2),'exit_code':p.returncode,'status':'成功' if p.returncode==0 else '失败','stdout':p.stdout.strip(),'stderr':p.stderr.strip()}
        except subprocess.TimeoutExpired as e:
            result={'id':sid,'name':name,'purpose':purpose,'command':cmd,'outputs':outs,'started':started,'duration_sec':round(time.time()-t,2),'exit_code':124,'status':'超时','stdout':(e.stdout or '').strip() if isinstance(e.stdout,str) else '', 'stderr':((e.stderr or '').strip() if isinstance(e.stderr,str) else '') + f'\n步骤超时：{timeout} 秒'}
        results.append(result); write_report(results, env)
        if result['exit_code'] != 0: break
    print(OUT)
    return 0 if all(r['exit_code']==0 for r in results) else 1
if __name__ == '__main__':
    raise SystemExit(main())
