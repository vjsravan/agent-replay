"""
Renders a run as a self-contained HTML timeline.

An agent run is a sequence with structure — model calls that decide, tool calls that
act, and a point where it went wrong. A flat JSON log makes you reconstruct that
structure in your head every time. A vertical timeline with expandable steps does not.

When a comparison is supplied, the divergence point is marked in place, so
"where did these two runs stop agreeing" is a glance rather than an investigation.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

from .cassette import Cassette, Event
from .compare import RunComparison

_CSS = """
:root{color-scheme:light dark;--bg:#fff;--fg:#15151a;--dim:#6b7280;--line:#e5e7eb;--panel:#fafafa;
      --llm:#7c3aed;--tool:#0d9488;--err:#dc2626;--div:#ea580c;--ok:#059669;}
@media(prefers-color-scheme:dark){:root{--bg:#0f1014;--fg:#e8e8ee;--dim:#9ca3af;--line:#272932;--panel:#16171d;}}
*{box-sizing:border-box}
body{margin:0;padding:2.25rem 1.25rem;background:var(--bg);color:var(--fg);
     font:15px/1.55 ui-sans-serif,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:920px;margin:0 auto}
h1{font-size:1.4rem;margin:0 0 .2rem;letter-spacing:-.01em}
.sub{color:var(--dim);font-size:.85rem;margin-bottom:1.6rem}
h2{font-size:.72rem;text-transform:uppercase;letter-spacing:.09em;color:var(--dim);margin:1.9rem 0 .6rem}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:.6rem;margin-bottom:1.4rem}
.card{border:1px solid var(--line);border-radius:10px;padding:.7rem .8rem;background:var(--panel)}
.card .k{font-size:.63rem;text-transform:uppercase;letter-spacing:.07em;color:var(--dim)}
.card .v{font-size:1.4rem;font-weight:650;margin-top:.1rem;font-variant-numeric:tabular-nums}
.banner{border:1px solid var(--div);border-left-width:3px;border-radius:8px;padding:.7rem .9rem;
        margin-bottom:1.3rem;background:color-mix(in srgb,var(--div) 8%,transparent);font-size:.88rem}
.banner.ok{border-color:var(--ok);background:color-mix(in srgb,var(--ok) 8%,transparent)}
.tl{position:relative;padding-left:1.6rem}
.tl:before{content:"";position:absolute;left:6px;top:.4rem;bottom:.4rem;width:2px;background:var(--line)}
.step{position:relative;margin-bottom:.5rem}
.step:before{content:"";position:absolute;left:-1.6rem;top:.85rem;width:11px;height:11px;border-radius:50%;
             background:var(--bg);border:2px solid var(--dim);margin-left:1px}
.step.llm:before{border-color:var(--llm)}
.step.tool:before{border-color:var(--tool)}
.step.err:before{border-color:var(--err);background:var(--err)}
.step.div:before{border-color:var(--div);background:var(--div);
                 box-shadow:0 0 0 4px color-mix(in srgb,var(--div) 25%,transparent)}
details{border:1px solid var(--line);border-radius:9px;background:var(--panel);overflow:hidden}
details[open]{border-color:var(--dim)}
summary{cursor:pointer;padding:.6rem .8rem;display:flex;gap:.55rem;align-items:center;flex-wrap:wrap;
        list-style:none;font-size:.86rem}
summary::-webkit-details-marker{display:none}
.tag{font:600 .6rem ui-monospace,Menlo,monospace;text-transform:uppercase;letter-spacing:.06em;
     padding:.1rem .35rem;border-radius:4px;color:#fff;flex-shrink:0}
.tag.llm{background:var(--llm)}.tag.tool{background:var(--tool)}
.tag.err{background:var(--err)}.tag.div{background:var(--div)}
.n{color:var(--dim);font:.72rem ui-monospace,Menlo,monospace;flex-shrink:0}
.txt{color:var(--fg);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1;min-width:0}
.meta{margin-left:auto;color:var(--dim);font:.7rem ui-monospace,Menlo,monospace;flex-shrink:0}
.body{border-top:1px solid var(--line);padding:.7rem .8rem;font-size:.82rem}
.body h4{margin:.55rem 0 .25rem;font-size:.62rem;text-transform:uppercase;letter-spacing:.07em;color:var(--dim)}
.body h4:first-child{margin-top:0}
pre{margin:0;padding:.55rem .7rem;background:var(--bg);border:1px solid var(--line);border-radius:6px;
    overflow-x:auto;font:.76rem ui-monospace,"SF Mono",Menlo,monospace;white-space:pre-wrap;word-break:break-word}
.tablewrap{overflow-x:auto;border:1px solid var(--line);border-radius:10px}
table{border-collapse:collapse;width:100%;font-size:.82rem}
th,td{text-align:left;padding:.45rem .7rem;border-bottom:1px solid var(--line);white-space:nowrap}
th{font-size:.64rem;text-transform:uppercase;letter-spacing:.05em;color:var(--dim);font-weight:600}
tr:last-child td{border-bottom:none}
td.same{color:var(--dim)}td.changed{color:var(--div);font-weight:600}
code{font:.82em ui-monospace,Menlo,monospace;background:color-mix(in srgb,var(--fg) 8%,transparent);
     padding:.08em .32em;border-radius:4px}
"""


def _pretty(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, str):
        return value
    return json.dumps(value, indent=2, default=str)


def _step_html(ev: Event, *, diverged: bool) -> str:
    e = html.escape
    classes = [ev.kind]
    if not ev.ok:
        classes.append("err")
    if diverged:
        classes.append("div")

    tags = f'<span class="tag {ev.kind}">{e(ev.kind)}</span>'
    if not ev.ok:
        tags += '<span class="tag err">error</span>'
    if diverged:
        tags += '<span class="tag div">diverged</span>'

    meta = f"{ev.duration_ms:.0f} ms"
    if ev.tokens:
        meta += f" · {ev.tokens} tok"
    if ev.cost_usd:
        meta += f" · ${ev.cost_usd:.4f}"

    body = f'<h4>request</h4><pre>{e(_pretty(ev.request))}</pre>'
    if ev.error:
        body += f'<h4>error</h4><pre>{e(ev.error)}</pre>'
    else:
        body += f'<h4>response</h4><pre>{e(_pretty(ev.response))}</pre>'
    body += f'<h4>signature</h4><pre>{e(ev.signature)}</pre>'

    return (
        f'<div class="step {" ".join(classes)}"><details>'
        f'<summary><span class="n">#{ev.index}</span>{tags}'
        f'<span class="txt">{e(ev.name)} — {e(ev.summary())}</span>'
        f'<span class="meta">{e(meta)}</span></summary>'
        f'<div class="body">{body}</div>'
        f'</details></div>'
    )


def _comparison_html(cmp: RunComparison | None) -> str:
    if cmp is None:
        return ""
    e = html.escape
    rows = "".join(
        f'<tr><td>#{s.step}</td>'
        f'<td class="{"same" if s.status == "same" else "changed"}">{e(s.status)}</td>'
        f'<td>{e(s.a.name) if s.a else "—"}</td>'
        f'<td>{e(s.b.name) if s.b else "—"}</td>'
        f'<td>{e(s.a.summary()[:60]) if s.a else "—"}</td></tr>'
        for s in cmp.steps
    )
    return (
        f'<h2>Comparison — {e(cmp.summary())}</h2>'
        f'<div class="tablewrap"><table>'
        f'<tr><th>step</th><th>status</th><th>{e(cmp.a_label)}</th><th>{e(cmp.b_label)}</th><th>request</th></tr>'
        f'{rows}</table></div>'
    )


def render(cassette: Cassette, *, comparison: RunComparison | None = None,
           divergence_step: int | None = None, title: str = "Agent run") -> str:
    e = html.escape
    counts = cassette.counts_by_kind()

    cards = [
        ("steps", str(len(cassette.events))),
        ("llm calls", str(counts.get("llm", 0))),
        ("tool calls", str(counts.get("tool", 0))),
        ("tokens", f"{cassette.total_tokens:,}"),
        ("cost", f"${cassette.total_cost:.4f}"),
        ("duration", f"{cassette.total_duration_ms:.0f} ms"),
    ]
    if cassette.error_count:
        cards.append(("errors", str(cassette.error_count)))

    if divergence_step is not None:
        banner = (f'<div class="banner">Replay diverged at <b>step {divergence_step}</b> — '
                  f'the agent made a request it did not make when recorded. '
                  f'Everything before that point replayed byte for byte.</div>')
    elif comparison is not None and comparison.identical:
        banner = '<div class="banner ok">Replay was deterministic — every step matched the recording.</div>'
    else:
        banner = ""

    steps = "".join(
        _step_html(ev, diverged=(divergence_step is not None and ev.index == divergence_step))
        for ev in cassette.events
    )

    final = (f'<h2>Final output</h2><pre>{e(cassette.final_output)}</pre>'
             if cassette.final_output else "")

    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{e(title)} — {e(cassette.label)}</title>"
        f"<style>{_CSS}</style></head><body><div class='wrap'>"
        f"<h1>{e(title)}</h1>"
        f"<div class='sub'>{e(cassette.label)} · run <code>{e(cassette.run_id)}</code> · {e(cassette.created_at)}</div>"
        "<div class='cards'>"
        + "".join(f"<div class='card'><div class='k'>{e(k)}</div><div class='v'>{e(v)}</div></div>"
                  for k, v in cards)
        + "</div>"
        f"{banner}"
        f"<h2>Timeline</h2><div class='tl'>{steps}</div>"
        f"{final}"
        f"{_comparison_html(comparison)}"
        "</div></body></html>"
    )


def write(cassette: Cassette, path: str | Path, **kwargs) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render(cassette, **kwargs), encoding="utf-8")
    return p
