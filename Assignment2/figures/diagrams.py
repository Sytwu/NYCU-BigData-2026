"""Method diagrams for the slides: hand-laid SVG, rendered to PNG (2x) with rsvg-convert.

    python -m figures.diagrams        # writes figures/fig_*.svg and figures/fig_*.png
"""
import subprocess
from functools import cache
from pathlib import Path

OUT = Path(__file__).resolve().parent
SANS, SERIF = "Helvetica, Arial, sans-serif", "Latin Modern Roman, STIX, serif"
INK, MUTED, FAINT, RULE, NAVY = "#1f2433", "#5a6070", "#9aa0ab", "#e3e5ea", "#2e3a8c"
MOD = "#eef0f4"  # fill of model blocks (projector, MLP): neutral, so colour stays for table types
TYPE = {  # table -> colour, in the validated categorical order (dataviz reference palette)
    "Users": "#2a78d6", "IssueComments": "#6250d6", "PullRequests": "#1baf7a", "Issues": "#eda100",
    "PRReviewComments": "#e87ba4", "Pushes": "#008300", "PRReviews": "#eb6834", "Repositories": "#e34948"}
_markers = set()


def tint(c, a):
    """c mixed with white: a = 1 keeps c, a = 0 is white."""
    return "#" + "".join(f"{round(255 - (255 - int(c[i:i + 2], 16)) * a):02x}" for i in (1, 3, 5))


def T(x, y, s, size=20, anchor="middle", weight="normal", fill=INK, font=SANS, italic=False, extra=""):
    return (f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}"{" font-style=" + chr(34) + "italic" + chr(34) if italic else ""} {extra}>{s}</text>')


def M(s, size=None):
    """Italic serif math inside a T(); `_x` in s becomes a subscript (only at the end)."""
    base, _, sub = s.partition("_")
    sz = f' font-size="{size}"' if size else ""
    out = f'<tspan font-family="{SERIF}" font-style="italic"{sz}>{base}</tspan>'
    return out + (f'<tspan font-family="{SERIF}" font-style="italic" font-size="0.7em" dy="0.3em">{sub}</tspan>' if sub else "")


def R(x, y, w, h, stroke=FAINT, fill="none", rx=10, sw=2, dash="", extra=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d} {extra}/>'


def P(d, color=MUTED, sw=2, dash="", head=True, op=1, fill="none"):
    """Path, with an arrowhead at its end unless head=False."""
    if head:
        _markers.add(color)
    m = f' marker-end="url(#a{color[1:]})"' if head else ""
    ds = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<path d="{d}" fill="{fill}" stroke="{color}" stroke-width="{sw}" stroke-opacity="{op}"{ds}{m}/>'


def C(x, y, r, color, sw=1.8, fill=None):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill or tint(color, .25)}" stroke="{color}" stroke-width="{sw}"/>'


def save(name, w, h, body):
    defs = "".join(f'<marker id="a{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                   f'markerUnits="userSpaceOnUse" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
                   for c in sorted(_markers))
    defs += (f'<marker id="hollow" viewBox="-1 -1 12 12" refX="9" refY="5" markerWidth="7" markerHeight="7" markerUnits="userSpaceOnUse" '
             f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="white" stroke="{INK}" stroke-width="1.5"/></marker>')
    defs = defs.replace('markerWidth="7" markerHeight="7"', 'markerWidth="10" markerHeight="10"')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
           f'<defs>{defs}</defs><rect width="{w}" height="{h}" fill="white"/>{body}</svg>')
    (OUT / f"{name}.svg").write_text(svg)
    subprocess.run(["rsvg-convert", "-z", "2", "-o", OUT / f"{name}.png", OUT / f"{name}.svg"], check=True)


# ---------------------------------------------------------------- Q1: schema graph
def card(x, y, w, t, rows, head=44, rh=32):
    """A table: coloured header, then (column, tag) rows; tag in PK / FK / time / later / ''."""
    c, h = TYPE[t], head + rh * len(rows)
    s = R(x, y, w, h, c, "white", 8, 2)
    s += f'<path d="M{x + 1},{y + head} V{y + 8} Q{x + 1},{y + 1} {x + 8},{y + 1} H{x + w - 8} Q{x + w - 1},{y + 1} {x + w - 1},{y + 8} V{y + head} Z" fill="{tint(c, .22)}"/>'
    s += f'<line x1="{x}" x2="{x + w}" y1="{y + head}" y2="{y + head}" stroke="{c}" stroke-width="2"/>'
    s += T(x + w / 2, y + 29, t, 20, weight="bold")
    for i, (col, tag) in enumerate(rows):
        cy = y + head + rh * i + rh / 2
        if i:
            s += f'<line x1="{x + 8}" x2="{x + w - 8}" y1="{cy - rh / 2}" y2="{cy - rh / 2}" stroke="{RULE}"/>'
        later = tag == "later"
        s += T(x + 12, cy + 6, col, 17, "start", "bold" if tag == "PK" else "normal",
               FAINT if later else MUTED if tag in ("time", "") else INK, italic=tag == "time")
        if later:
            s += f'<line x1="{x + 10}" x2="{x + 14 + 8.4 * len(col)}" y1="{cy}" y2="{cy}" stroke="{FAINT}" stroke-width="1.5"/>'
        if tag in ("PK", "FK", "time"):
            fill, fg = {"PK": (NAVY, "white"), "FK": ("white", NAVY), "time": (RULE, MUTED)}[tag]
            tw = 42 if tag == "time" else 32
            s += R(x + w - 12 - tw, cy - 11, tw, 22, NAVY if tag != "time" else RULE, fill, 11, 1.5)
            s += T(x + w - 12 - tw / 2, cy + 5, tag, 13, weight="bold", fill=fg)
    return s, h


def hub(x, y, w, t, cols):
    """Users / Repositories as a wide bar: name on the left, columns inline."""
    c = TYPE[t]
    s = R(x, y, w, 56, c, "white", 8, 2)
    s += f'<path d="M{x + 1},{y + 55} V{y + 8} Q{x + 1},{y + 1} {x + 8},{y + 1} H{x + 190} V{y + 55} Z" fill="{tint(c, .22)}"/>'
    s += f'<line x1="{x + 190}" x2="{x + 190}" y1="{y}" y2="{y + 56}" stroke="{c}" stroke-width="2"/>'
    s += T(x + 95, y + 35, t, 20, weight="bold")
    s += T(x + 214, y + 35, cols, 17, "start", fill=MUTED)
    return s


def schema():
    W, H, top = 1728, 730, 190
    tables = [  # (table, width, rows, FKs to Users)
        ("IssueComments", 220, [("comment_id", "PK"), ("issue_id", "FK"), ("repo_id", "FK"), ("author_id", "FK"),
                                ("is_pull_request", ""), ("via_app", ""), ("created_at", "time")], "author_id"),
        ("Issues", 226, [("issue_id", "PK"), ("repo_id", "FK"), ("author_id", "FK"), ("assignee_id", "FK"),
                         ("pull_request_id", "FK"), ("labels, locked, is_pr", ""), ("first_seen_at", "time"),
                         ("closed_at", "later"), ("state_reason", "later")], "author_id, assignee_id"),
        ("PullRequests", 226, [("pr_id", "PK"), ("repo_id", "FK"), ("author_id", "FK"), ("draft, is_cross_repo", ""),
                               ("first_seen_at", "time"), ("merged_by_id", "later"), ("merged_at", "later"),
                               ("closed_at", "later")], "author_id"),
        ("PRReviews", 216, [("review_id", "PK"), ("pr_id", "FK"), ("repo_id", "FK"), ("reviewer_id", "FK"),
                            ("state", ""), ("first_seen_at", "time"), ("dismissed_at", "later")], "reviewer_id"),
        ("PRReviewComments", 270, [("comment_id", "PK"), ("pr_id", "FK"), ("repo_id", "FK"), ("author_id", "FK"),
                                   ("pull_request_review_id", "FK"), ("in_reply_to_id", "FK"), ("position (outdated)", ""),
                                   ("created_at", "time")], "author_id"),
        ("Pushes", 190, [("push_id", "PK"), ("user_id", "FK"), ("repo_id", "FK"), ("is_new_ref", ""),
                         ("created_at", "time")], "user_id"),
    ]
    gaps = [56, 56, 56, 56, 70]
    x, pos, body, edges = 43, {}, "", ""
    for (t, w, rows, ufk), g in zip(tables, gaps + [0]):
        s, h = card(x, top, w, t, rows)
        body += s
        pos[t] = (x, w, h, [r[0] for r in rows])
        x += w + g
    row_y = lambda t, col: top + 44 + 32 * pos[t][3].index(col) + 16
    # FKs to the two hubs: one line per table, labelled with its FK columns
    for t, w, rows, ufk in tables:
        x0, _, h, _ = pos[t]
        cx = x0 + w / 2
        edges += P(f"M{cx},{top} V{82}", MUTED, 2)
        edges += T(cx + 8, 150, ufk, 15, "start", fill=MUTED, italic=True)
        edges += P(f"M{cx},{top + h} V{H - 120}", MUTED, 2)
        edges += T(cx + 8, top + h + 30, "repo_id", 15, "start", fill=MUTED, italic=True)
    # FKs between event tables, row to row
    def side(src, col, dst, label=""):
        sx, sw, *_ = pos[src]
        dx, dw, *_ = pos[dst]
        y1, y2 = row_y(src, col), row_y(dst, pos[dst][3][0])
        x1, x2 = (sx + sw, dx) if dx > sx else (sx, dx + dw)
        m = (x1 + x2) / 2
        return P(f"M{x1},{y1} C{m},{y1} {m},{y2} {x2},{y2}", INK, 2)
    edges += side("IssueComments", "issue_id", "Issues")
    edges += side("Issues", "pull_request_id", "PullRequests")
    edges += side("PRReviews", "pr_id", "PullRequests")
    edges += side("PRReviewComments", "pull_request_review_id", "PRReviews")
    # PRReviewComments.pr_id skips over PRReviews: route under it
    rx, rw, rh, _ = pos["PRReviewComments"]
    px, pw, ph, _ = pos["PullRequests"]
    yb = top + max(rh, ph) + 52
    edges += P(f"M{rx + 40},{top + rh} C{rx + 40},{yb} {rx + 40},{yb} {rx},{yb} H{px + pw - 10} "
               f"C{px + pw - 40},{yb} {px + pw - 40},{yb} {px + pw - 40},{top + ph}", INK, 2)
    edges += T(px + pw + 60, yb - 8, "pr_id", 15, fill=MUTED, italic=True)
    # in_reply_to_id: self-loop on the right edge
    y1, y2 = row_y("PRReviewComments", "in_reply_to_id"), row_y("PRReviewComments", "comment_id")
    edges += P(f"M{rx + rw},{y1} C{rx + rw + 60},{y1} {rx + rw + 60},{y2} {rx + rw},{y2}", INK, 2)
    body = (hub(20, 26, W - 40, "Users", "user_id (PK)  ·  github_user_id  ·  login  ·  is_bot  ·  is_cohort  ·  "
                "<tspan font-style='italic'>first_seen_at (time)</tspan>")
            + hub(20, H - 120, W - 40, "Repositories", "repo_id (PK)  ·  github_repo_id  ·  name  ·  owner / org  ·  "
                  "<tspan font-style='italic'>first_seen_at (time)</tspan>") + edges + body)
    # legend
    ly = H - 24
    lg = R(20, ly - 16, 32, 22, NAVY, NAVY, 11, 1.5) + T(36, ly, "PK", 13, weight="bold", fill="white")
    lg += T(62, ly, "primary key", 16, "start", fill=MUTED)
    lg += R(180, ly - 16, 32, 22, NAVY, "white", 11, 1.5) + T(196, ly, "FK", 13, weight="bold", fill=NAVY)
    lg += T(222, ly, "foreign key  →  arrow to the referenced table (19 used)", 16, "start", fill=MUTED)
    lg += R(660, ly - 16, 42, 22, RULE, RULE, 11, 1.5) + T(681, ly, "time", 13, weight="bold", fill=MUTED)
    lg += T(712, ly, "row time: decides when a row enters the graph", 16, "start", fill=MUTED)
    lg += f'<line x1="1110" x2="1210" y1="{ly - 5}" y2="{ly - 5}" stroke="{FAINT}" stroke-width="1.5"/>'
    lg += T(1110, ly, "known later", 16, "start", fill=FAINT)
    lg += T(1222, ly, "filled in after the row appears: never used", 16, "start", fill=MUTED)
    save("fig_schema", W, H, body + lg)


# ---------------------------------------------------------------- shared glyphs
@cache
def _font(upright):
    """Latin Modern Roman (what SERIF renders as) at 100 px, to measure sub/superscript widths."""
    from PIL import ImageFont
    return ImageFont.truetype(f"/usr/share/texmf/fonts/opentype/public/lm/lmroman10-{'regular' if upright else 'italic'}.otf", 100)


def eq(x, y, segs, size=26, anchor="middle"):
    """Math line: segs = [(text, pos[, colour])], pos 0 base / 1 subscript / -1 superscript / -2 superscript stacked
    over the preceding subscript; upright when text starts with '!'."""
    wid = lambda t, up=False: _font(up).getlength(t) / 100 * .68 * size
    out, cur, pad, sub_w, back = "", 0, 0, 0, 0
    for txt, pos, *col in segs:
        off = {0: 0, 1: .3 * size, -1: -.42 * size, -2: -.42 * size}[pos]
        up, core = txt.startswith("!"), txt.lstrip("!")
        dx = (pad + len(core) - len(core.lstrip())) * .3 * size + back
        back = 0
        if pos == -2:  # stack: jump back over the subscript, then forward past whichever is longer
            ic = .16 * size  # italic correction: the superscript starts right of the slanted letter's top
            dx -= sub_w - ic
            back = max(0, sub_w - ic - wid(core.strip(), up))
        sub_w = wid(core.strip(), up) if pos == 1 else 0
        pad = len(core) - len(core.rstrip())
        out += (f'<tspan dx="{dx:.1f}" dy="{off - cur:.1f}" font-size="{size * (.68 if pos else 1):.0f}"'
                f'{"" if up else " font-style=" + chr(34) + "italic" + chr(34)}{" fill=" + chr(34) + col[0] + chr(34) if col else ""}>{core.strip()}</tspan>')
        cur = off
    return f'<text x="{x}" y="{y}" font-family="{SERIF}" fill="{INK}" text-anchor="{anchor}">{out}</text>'


def vec(x, y, n, c, cell=20, horiz=False):
    """An embedding as a strip of n cells."""
    a = [.25, .55, .4, .8, .3, .65, .45, .7, .35, .6]
    return "".join(R(x + i * cell * horiz, y + i * cell * (not horiz), cell, cell, c, tint(c, a[i % 10]), 0, 1.2) for i in range(n))


def grid(x, y, rows, cols, c, cell=14, seed=3):
    """A small heat-map, e.g. the 6 x 8 count matrix."""
    out = ""
    for i in range(rows):
        for j in range(cols):
            v = ((i * 7 + j * 3 + seed) % 10) / 10 * (j + 2) / (cols + 1)
            out += R(x + j * cell, y + i * cell, cell, cell, "white", tint(c, .08 + .9 * v), 0, 1)
    return out


def title(x, y, s):
    return T(x, y, s, 20, "start", "bold", INK)


# ---------------------------------------------------------------- Q2: table -> graph -> embedding -> message passing
# An illustrative user u and a few rows around them (made-up short ids); time columns left out (that is Q3).
EX = {  # key -> (table, centre of the row card in a 700 x 720 frame, [(column, value, tag)]); laid out around u
    "u": ("Users", (350, 365), [("user_id", "7", "PK"), ("is_bot", "False", ""), ("is_cohort", "True", "")]),
    "pr": ("PullRequests", (175, 200), [("pr_id", "31", "PK"), ("repo_id", "3", "FK"), ("author_id", "7", "FK")]),
    "is": ("Issues", (525, 200), [("issue_id", "52", "PK"), ("repo_id", "3", "FK"), ("author_id", "7", "FK")]),
    "rp": ("Repositories", (350, 55), [("repo_id", "3", "PK"), ("org_id", "9", "")]),
    "ic": ("IssueComments", (660, 405), [("comment_id", "88", "PK"), ("issue_id", "52", "FK"),
                                         ("repo_id", "3", "FK"), ("author_id", "12", "FK")]),
    "u2": ("Users", (430, 640), [("user_id", "12", "PK"), ("is_bot", "False", ""), ("is_cohort", "False", "")]),
    "ps": ("Pushes", (75, 365), [("push_id", "104", "PK"), ("user_id", "7", "FK"), ("repo_id", "5", "FK")]),
    "ps2": ("Pushes", (205, 565), [("push_id", "105", "PK"), ("user_id", "7", "FK"), ("repo_id", "5", "FK")]),
    "rp2": ("Repositories", (40, 690), [("repo_id", "5", "PK"), ("org_id", "–", "")]),
}
EX_E = [("pr", "u"), ("is", "u"), ("pr", "rp"), ("is", "rp"), ("ic", "is"), ("ic", "rp"), ("ic", "u2"),  # FK: child -> parent
        ("ps", "u"), ("ps2", "u"), ("ps", "rp2"), ("ps2", "rp2")]
LOOP = {("ic", "rp"): 40, ("ps", "rp2"): -40}  # routed around the outside: px beyond the right (+) / left (-) card edge
CW, CH, CR = 128, 32, 26  # row card width, header, row height


def ex_box(k):
    t, (cx, cy), rows = EX[k]
    h = CH + CR * len(rows)
    return cx - CW / 2, cy - h / 2, CW, h


def table_card(x, y, t, rows, c, w=CW):
    """A row: coloured header with the table name, then (column, value, tag) lines."""
    h = CH + CR * len(rows)
    s = R(x, y, w, h, c, "white", 6, 1.5)
    s += f'<path d="M{x + 1},{y + CH} V{y + 8} Q{x + 1},{y + 1} {x + 8},{y + 1} H{x + w - 8} Q{x + w - 1},{y + 1} {x + w - 1},{y + 8} V{y + CH} Z" fill="{tint(c, .22)}"/>'
    s += f'<line x1="{x}" x2="{x + w}" y1="{y + CH}" y2="{y + CH}" stroke="{c}" stroke-width="1.5"/>'
    s += T(x + w / 2, y + 22, t, 15, weight="bold")
    for i, (col, val, tag) in enumerate(rows):
        cy = y + CH + CR * i + CR / 2 + 5
        if i:
            s += f'<line x1="{x + 8}" x2="{x + w - 8}" y1="{cy - CR / 2 - 5}" y2="{cy - CR / 2 - 5}" stroke="{RULE}"/>'
        s += T(x + 8, cy - 1, col, 13, "start", "bold" if tag == "PK" else "normal", INK if tag else MUTED)
        s += T(x + w - 8, cy - 1, val, 13, "end", "bold" if tag else "normal", NAVY if tag == "FK" else INK)
    return s


def rowcard(k, x0=0, y0=0):
    t, _, rows = EX[k]
    x, y, _, _ = ex_box(k)
    return table_card(x + x0, y + y0, t, rows, TYPE[t])


def E(d, sw=1.5, color=MUTED):
    """An FK edge drawn from the child row to the parent row: filled head = FK, hollow head at the start = its reverse."""
    _markers.add(INK)
    return (f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" marker-end="url(#a{INK[1:]})" '
            f'marker-start="url(#hollow)"/>')


def ex_edges(x0=0, y0=0):
    """FK edges from the child's FK line to the parent's PK line, like the schema: S-curves between facing sides,
    or a loop around the outside (LOOP); heads landing on the same side of one line are spread apart."""
    plan = []
    for a, b in EX_E:
        fk = next(i for i, (_, v, tag) in enumerate(EX[a][2]) if tag == "FK" and v == EX[b][2][0][1])
        ax, ay, aw, _ = ex_box(a)
        bx, by, bw, _ = ex_box(b)
        y1, y2 = ay + CH + CR * fk + CR / 2, by + CH + CR / 2
        o = LOOP.get((a, b))
        if o is None:
            s = 1 if bx > ax else -1
            x1, x2 = (ax + aw + 2, bx - 2) if s > 0 else (ax - 2, bx + bw + 2)
        else:
            x1, x2 = (ax + aw + 2, bx + bw + 2) if o > 0 else (ax - 2, bx - 2)
        plan.append([x1, y1, x2, y2, o])
    for key in {(p[2], p[3]) for p in plan}:
        same = sorted((p for p in plan if (p[2], p[3]) == key), key=lambda p: p[1])
        for j, p in enumerate(same):
            p[3] += (j - (len(same) - 1) / 2) * 8
    out = ""
    for x1, y1, x2, y2, o in plan:
        if o is None:
            s, k = (1 if x2 > x1 else -1), max(40, abs(x2 - x1) / 2)
            d = f"M{x1 + x0:.0f},{y1 + y0:.0f} C{x1 + s * k + x0:.0f},{y1 + y0:.0f} {x2 - s * k + x0:.0f},{y2 + y0:.0f} {x2 + x0:.0f},{y2 + y0:.0f}"
        else:
            xo = (max(x1, x2) + o) if o > 0 else (min(x1, x2) + o)
            d = f"M{x1 + x0:.0f},{y1 + y0:.0f} C{xo + x0:.0f},{y1 + y0:.0f} {xo + x0:.0f},{y2 + y0:.0f} {x2 + x0:.0f},{y2 + y0:.0f}"
        out += E(d)
    return out


def rows_panel(x0, y0):
    return ex_edges(x0, y0) + "".join(rowcard(k, x0, y0) for k in EX)


ROWS_BOX = (-70, 5, 775, 740)  # x, y range the rows panel draws in (loops included)


def edge_legend(x, y):
    s = P(f"M{x},{y} H{x + 70}", MUTED, 1.6) + T(x + 84, y + 6, "FK: child → parent", 17, "start", fill=INK)
    s += f'<path d="M{x + 70},{y + 30} H{x}" stroke="{MUTED}" stroke-width="1.6" marker-end="url(#hollow)"/>'
    s += T(x + 84, y + 36, "reverse: parent → child", 17, "start", fill=INK)
    return s


def table_to_graph():
    W, H = 1776, 820
    # (a) schema as a type graph: Users | event tables | Repositories, one arrow per FK
    body = title(10, 32, "(a) Schema: 8 tables")
    ev = ["IssueComments", "Issues", "PullRequests", "PRReviews", "PRReviewComments", "Pushes"]
    bx, bw, bh, by = 230, 220, 62, [96 + 112 * i for i in range(6)]
    top, bot = 76, by[-1] + bh + 20
    for t, x in (("Users", 10), ("Repositories", 540)):
        c = TYPE[t]
        body += R(x, top, 130, bot - top, c, tint(c, .18), 6, 1.5) + T(x + 65, (top + bot) / 2 + 6, t, 18, weight="bold")
    for t, y in zip(ev, by):
        c = TYPE[t]
        body += R(bx, y, bw, bh, c, tint(c, .18), 6, 1.5) + T(bx + bw / 2, y + bh / 2 + 7, t, 18, weight="bold")
        cy = y + bh / 2
        for dy in ((-9, 9) if t == "Issues" else (0,)):  # Issues: author_id and assignee_id
            body += P(f"M{bx},{cy + dy} H{143}", MUTED, 1.6)
        body += P(f"M{bx + bw},{cy} H{537}", MUTED, 1.6)
    down = lambda i, j, x: P(f"M{x},{by[i] + bh if j > i else by[i]} V{by[j] + 3 if j > i else by[j] + bh + 3}", MUTED, 1.6)
    body += down(0, 1, 290) + down(1, 2, 290) + down(3, 2, 390) + down(4, 3, 390)
    body += P(f"M{bx + bw},{by[4] + 12} C{bx + bw + 50},{by[4] + 12} {bx + bw + 50},{by[2] + bh - 12} {bx + bw + 3},{by[2] + bh - 12}", MUTED, 1.6)
    body += P(f"M{bx + 150},{by[4] + bh} C{bx + 150},{by[4] + bh + 34} {bx + 205},{by[4] + bh + 34} {bx + 205},{by[4] + bh + 3}", MUTED, 1.6)
    body += T(340, bot + 34, "19 FKs", 17, fill=MUTED)

    # (b) one user's rows, laid out around u: row -> node, FK line -> edge (+ reverse)
    body += title(720, 32, "(b) Rows around a user u")
    body += rows_panel(770, 62)
    lx, ly, lw, lh = 1376, 612, 390, 180
    body += R(lx, ly, lw, lh, RULE, "#f7f8fa", 10, 1.5)
    body += T(lx + 22, ly + 38, "row → node", 18, "start", "bold", INK) + T(lx + 210, ly + 38, "FK → edge", 18, "start", "bold", INK)
    body += edge_legend(lx + 22, ly + 78)
    body += T(lx + 22, ly + 156, "37 edge types = 19 FKs + 18 reverses", 16, "start", fill=MUTED)
    save("fig_table_to_graph", W, H, body)


RAD = {"u": (0, 0), "pr": (-125, 1), "is": (-55, 1), "ps": (175, 1), "ps2": (125, 1),  # (angle, hop)
       "rp": (-90, 2), "ic": (-5, 2), "rp2": (150, 2), "u2": (25, 3)}
SHORT = {"u": "u", "pr": "pr", "is": "is", "rp": "rp", "ic": "ic", "u2": "u′", "ps": "ps", "ps2": "ps′", "rp2": "rp′"}
TSHORT = {"Users": "U", "PullRequests": "PR", "Issues": "Is", "Repositories": "Rp", "IssueComments": "IC", "Pushes": "Ps"}


def rad_graph(cx, cy, rings, r=20, edges=None):
    """The example graph around u: dashed grey ring per hop, node k on ring RAD[k][1] at angle RAD[k][0]."""
    import math
    xy = {k: (cx + ([0] + list(rings))[h] * math.cos(math.radians(a)), cy + ([0] + list(rings))[h] * math.sin(math.radians(a)))
          for k, (a, h) in RAD.items()}
    out = "".join(f'<circle cx="{cx}" cy="{cy}" r="{rr}" fill="none" stroke="#d5d8de" stroke-width="1.5" stroke-dasharray="5 6"/>'
                  for rr in rings)
    for i, rr in enumerate(rings):
        out += T(f"{cx + rr * math.cos(math.radians(62)) + 6:.0f}", f"{cy + rr * math.sin(math.radians(62)) + 22:.0f}",
                 f"hop {i + 1}", 15, "start", fill=FAINT)
    out += edges(xy) if edges else "".join(
        f'<line x1="{xy[a][0]:.0f}" y1="{xy[a][1]:.0f}" x2="{xy[b][0]:.0f}" y2="{xy[b][1]:.0f}" stroke="#b9bdc7" stroke-width="1.8"/>'
        for a, b in EX_E)
    for k, (t, *_) in EX.items():
        big = k == "u"
        out += C(f"{xy[k][0]:.0f}", f"{xy[k][1]:.0f}", r * (1.3 if big else 1), TYPE[t], 2.2 if big else 1.8, TYPE[t] if big else None)
    out += T(f"{xy['u'][0]:.0f}", f"{xy['u'][1] + 9:.0f}", "u", 26, fill="white", font=SERIF, italic=True)
    return out, xy


def ring_edges(xy, r=20, late=()):
    """The FK edges of the ring graph, node border to node border: filled head = FK, hollow = reverse; faint if masked."""
    _markers.add(INK)
    out = ""
    for a, b in EX_E:
        (x1, y1), (x2, y2) = xy[a], xy[b]
        d = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** .5
        ux, uy = (x2 - x1) / d, (y2 - y1) / d
        ra, rb = (r * 1.3 if a == "u" else r) + 3, (r * 1.3 if b == "u" else r) + 3
        p = f"M{x1 + ux * ra:.0f},{y1 + uy * ra:.0f} L{x2 - ux * rb:.0f},{y2 - uy * rb:.0f}"
        if {a, b} & set(late):
            out += f'<path d="{p}" stroke="{RULE}" stroke-width="2" stroke-dasharray="5 5"/>'
        else:
            out += f'<path d="{p}" stroke="#9aa0ab" stroke-width="1.8" marker-end="url(#a{INK[1:]})" marker-start="url(#hollow)"/>'
    return out


def h(k, l, c=None, stack=True):
    c = c or TYPE[EX[k][0]]
    return [("h", 0, c), (SHORT[k], 1, c), (f"!({l})", -2 if stack else -1, c)]


def Wr(src, dst, fk):
    """Weight of edge type (src table, fk, dst table): direction as subscript, FK column (short) on top."""
    return [("W", 0), (f"{TSHORT[src]}→{TSHORT[dst]}", 1), (fk + " ", -2)]


def projector(x, cy, name):
    """A trapezoid like the MLP's, with the projector symbol phi_name."""
    return (f'<path d="M{x},{cy - 55} L{x + 80},{cy - 30} V{cy + 30} L{x},{cy + 55} Z" fill="{MOD}" stroke="{MUTED}" stroke-width="1.6"/>'
            + eq(x + 38, cy + 8, [("φ", 0), (name, 1)], 26))


def vsep(x, y1, y2):
    return f'<line x1="{x}" x2="{x}" y1="{y1}" y2="{y2}" stroke="{RULE}" stroke-width="2"/>'


def brace(x, y1, y2, label, size=15):
    """A right-hand bracket over [y1, y2] with a label, e.g. the size of a vector."""
    m = (y1 + y2) / 2
    return (f'<path d="M{x},{y1} h6 V{m - 5} l5,5 l-5,5 V{y2} h-6" fill="none" stroke="{MUTED}" stroke-width="1.5"/>'
            + T(x + 17, m + 5, label, size, "start", fill=MUTED))


def graph_to_embed():
    W, H = 1776, 760
    # (a) the rows from the previous figure
    bx0, by0, bx1, by1 = ROWS_BOX
    s = 590 / (bx1 - bx0)
    body = title(10, 32, "(a) Rows")
    body += f'<g transform="translate({10 - bx0 * s:.0f},{400 - (by0 + by1) / 2 * s:.0f}) scale({s:.3f})">{rows_panel(0, 0)}</g>'
    body += vsep(615, 60, H - 30)
    # (b) the same graph, rows as dots, hops as rings, FK edges with both heads
    body += title(640, 32, "(b) Graph")
    g, _ = rad_graph(905, 400, (85, 170, 255), 20, ring_edges)
    body += g
    body += vsep(1190, 60, H - 30)

    # (c) node: row -> feature vector x -> projector phi -> h^(0)
    x0 = 1212
    body += title(x0, 32, "(c) Node → embedding")
    for i, (k, feats) in enumerate([("u", [("one", 1), ("is_bot", 0), ("is_cohort", 1)]), ("rp", [("one", 1), ("org", 1)])]):
        t = EX[k][0]
        c, cy = TYPE[t], 150 + 215 * i
        body += rowcard(k, x0 + CW / 2 - EX[k][1][0], cy - EX[k][1][1])
        fx = x0 + CW + 50
        body += P(f"M{x0 + CW + 4},{cy} H{fx - 6}", MUTED, 1.6)
        top = cy - 18 * len(feats)
        for j, (f, v) in enumerate(feats):
            body += R(fx, top + 36 * j, 36, 36, c, tint(c, .12 + .5 * v), 0, 1.5) + T(fx + 18, top + 36 * j + 25, str(v), 17)
            body += T(fx + 42, top + 36 * j + 23, f, 13, "start", fill=MUTED)
        body += eq(fx + 18, top + 36 * len(feats) + 30, [("x", 0, c), (SHORT[k], 1, c)], 24)
        px = fx + 160
        body += P(f"M{fx + 104},{cy} H{px - 6}", MUTED, 1.6)
        body += projector(px, cy, TSHORT[t])
        sx = px + 140
        body += P(f"M{px + 84},{cy} H{sx - 6}", MUTED, 1.6)
        body += vec(sx, cy - 66, 6, c, 22)
        body += eq(sx + 11, cy + 102, h(k, 0), 24) + T(sx + 30, cy - 53, "64", 14, "start", fill=MUTED)
    body += T(x0 + 100, 497, "⋮  8 tables → 8 projectors φ", 16, fill=MUTED)

    # (d) edge type -> its own weight matrix (edges carry no features)
    body += title(x0, 545, "(d) Edge type → weight")
    rels = [("Issues", "author_id", "Users", "author", False), ("Repositories", "rev_repo_id", "Issues", "repo", True),
            ("IssueComments", "issue_id", "Issues", "issue", False)]
    for i, (a, fk, b, short, rev) in enumerate(rels):
        y = 590 + 50 * i
        body += C(x0 + 14, y, 13, TYPE[a], 1.8) + C(x0 + 96, y, 13, TYPE[b], 1.8)
        body += (f'<path d="M{x0 + 29},{y} H{x0 + 79}" stroke="{MUTED}" stroke-width="1.6" marker-end="url(#hollow)"/>' if rev
                 else P(f"M{x0 + 29},{y} H{x0 + 79}", MUTED, 1.6))
        body += T(x0 + 122, y + 6, f"{fk}", 16, "start", fill=INK)
        body += T(x0 + 250, y + 7, "⇒", 22, fill=MUTED)
        body += eq(x0 + 280, y + 6, Wr(a, b, short), 24, "start")
    body += T(x0 + 55, 590 + 50 * 3 - 6, "⋮", 22, fill=MUTED) + T(x0 + 122, 590 + 50 * 3 - 6, "37 edge types → 37 W (64 × 64)", 16, "start", fill=MUTED)
    save("fig_graph_to_embed", W, H, body)


def graph_relation():
    W, H = 1776, 810
    # messages that reach u, along the edge that carries them (filled head = FK, hollow = reverse), with its weight
    tree = [("pr", "u", 0, "author", (-62, 14)), ("is", "u", 0, "author", (62, 14)), ("rp", "pr", 1, "repo", (-62, -12)),
            ("rp", "is", 1, "repo", (62, -12)), ("ic", "is", 0, "issue", (30, -30)), ("u2", "ic", 1, "author", (58, 4)),
            ("ps", "u", 0, "user", (0, -14)), ("ps2", "u", 0, "user", (50, 24)), ("rp2", "ps", 1, "repo", (-50, 0)),
            ("rp2", "ps2", 1, "repo", (0, 40))]
    def edges(xy):
        out = f'<line x1="{xy["ic"][0]:.0f}" y1="{xy["ic"][1]:.0f}" x2="{xy["rp"][0]:.0f}" y2="{xy["rp"][1]:.0f}" stroke="{RULE}" stroke-width="1.8"/>'
        _markers.add(INK)
        for a, b, rev, fk, (ox, oy) in tree:
            (x1, y1), (x2, y2) = xy[a], xy[b]
            d = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** .5
            ux, uy = (x2 - x1) / d, (y2 - y1) / d
            ra, rb = (29 if a == "u" else 23), (31 if b == "u" else 25)
            m = "hollow" if rev else f"a{INK[1:]}"
            out += (f'<path d="M{x1 + ux * ra:.0f},{y1 + uy * ra:.0f} L{x2 - ux * rb:.0f},{y2 - uy * rb:.0f}" stroke="{MUTED}" '
                    f'stroke-width="1.8" marker-end="url(#{m})"/>')
            out += eq(f"{(x1 + x2) / 2 + ox:.0f}", f"{(y1 + y2) / 2 + oy:.0f}", Wr(EX[a][0], EX[b][0], fk), 20)
        return out
    body = title(10, 32, "(a) Messages towards u")
    g, xy = rad_graph(375, 420, (150, 255, 345), 22, edges)
    body += g
    lab = {"u": (64, 8), "pr": (-40, -28), "is": (40, -28), "rp": (0, -36), "ic": (48, -28), "u2": (0, 52),
           "ps": (-50, -24), "ps2": (40, 42), "rp2": (-30, 46)}
    for k, (dx, dy) in lab.items():
        body += eq(f"{xy[k][0] + dx:.0f}", f"{xy[k][1] + dy:.0f}", h(k, 0), 20)

    # right top: the update, hop by hop, written out in full
    x1, fx = 800, 872
    body += title(x1, 32, "(b) Update rule")
    upd = lambda k, l, terms: (h(k, l + 1) + [("! = ", 0)] + h(k, l) + [("! + ReLU( ", 0), ("W", 0), ("self ", 1)] + h(k, l)
                              + sum(([("! + ", 0)] + t for t in terms), []) + [("! )", 0)])
    for i, l in enumerate((0, 1)):
        y = 160 + 62 * i
        body += T(x1, y - 2, f"hop {l + 1}", 17, "start", "bold", FAINT)
        body += eq(fx, y, upd("u", l, [Wr("PullRequests", "Users", "author") + h("pr", l), Wr("Issues", "Users", "author") + h("is", l),
                                       Wr("Pushes", "Users", "user") + [("!· mean( ", 0)] + h("ps", l) + [("!, ", 0)] + h("ps2", l) + [("! )", 0)]]), 23, "start")
    body += T(x1, 96, "hop 0", 17, "start", "bold", FAINT)
    body += eq(fx, 98, h("u", 0) + [("! = ", 0), ("φ", 0), ("U", 1), ("!( ", 0), ("x", 0), ("u", 1), ("! )", 0)], 24, "start")
    body += T(x1, 280, "where", 17, "start", "bold", FAINT)
    body += eq(fx, 282, upd("pr", 0, [Wr("Repositories", "PullRequests", "repo") + h("rp", 0), Wr("Users", "PullRequests", "author") + h("u", 0)]), 22, "start")
    body += eq(fx, 334, upd("is", 0, [Wr("Repositories", "Issues", "repo") + h("rp", 0), Wr("IssueComments", "Issues", "issue") + h("ic", 0),
                                      Wr("Users", "Issues", "author") + h("u", 0)]), 22, "start")
    body += eq(fx, 376, [("!…", 0)], 22, "start")
    body += R(x1 - 10, 402, 980, 76, RULE, "#f7f8fa", 10, 1.5)
    body += eq(x1 + 480, 450, [("h", 0), ("v", 1), ("!(ℓ+1)", -2), ("! = ", 0), ("h", 0), ("v", 1), ("!(ℓ)", -2), ("! + ReLU( ", 0),
                               ("W", 0), ("self ", 1), ("h", 0), ("v", 1), ("!(ℓ)", -2), ("! + Σ", 0), ("r ", 1), ("W", 0), ("r ", 1),
                               ("!· mean", 0), ("w∈Nᵣ(v) ", 1), ("h", 0), ("w", 1), ("!(ℓ)", -2), ("! )", 0)], 26)
    body += T(x1 + 480, 506, "all nodes at once · 3 layers, each with its own W · 64 dims", 17, fill=MUTED)

    # right bottom: training head
    body += title(x1, 566, "(c) Prediction head")
    y = 680
    body += vec(x1 + 20, y - 66, 6, TYPE["Users"], 22)
    body += eq(x1 + 31, y + 102, h("u", 3, INK), 24)
    mx = x1 + 90
    body += P(f"M{x1 + 46},{y} H{mx - 4}", MUTED, 1.6)
    body += f'<path d="M{mx},{y - 55} L{mx + 80},{y - 30} V{y + 30} L{mx},{y + 55} Z" fill="{MOD}" stroke="{MUTED}" stroke-width="1.6"/>'
    body += T(mx + 40, y + 7, "MLP", 19, weight="bold")
    acts = ["open_pr", "open_issue", "issue_comment", "pr_review", "pr_review_comment", "push"]
    ox = mx + 160
    body += P(f"M{mx + 80},{y} H{ox - 44}", MUTED, 1.6)
    shade = [.7, .25, .5, .15, .1, .8]
    truth = [1, 0, 1, 0, 0, None]
    yt = y - 48
    for i, a in enumerate(acts):
        cx = ox + 74 * i
        body += R(cx, yt, 66, 40, NAVY, tint(NAVY, shade[i]), 0, 1.5)
        body += (hatch(cx, yt + 56, 66, 40) if truth[i] is None else R(cx, yt + 56, 66, 40, INK, "white", 0, 1.5) + T(cx + 33, yt + 83, str(truth[i]), 19))
        w1, _, w2 = a.rpartition("_") if a.count("_") == 2 else a.partition("_")
        body += T(cx + 33, yt + 122, w1.replace("_", " ") or w2, 14, fill=MUTED) + (T(cx + 33, yt + 140, w2, 14, fill=MUTED) if w1 else "")
    body += eq(ox - 12, yt + 28, [("ŷ", 0)], 24, "end") + eq(ox - 12, yt + 84, [("y", 0)], 24, "end")
    body += T(ox + 74 * 6 + 14, yt + 60, "masked BCE", 19, "start", "bold", INK)
    body += T(ox + 74 * 6 + 14, yt + 86, "(hatched = not scored)", 15, "start", fill=MUTED)
    save("fig_graph_relation", W, H, body)


# ---------------------------------------------------------------- Q3: temporal snapshots
def hatch(x, y, w, h, c=FAINT):
    """A hatched box (gap day / masked label)."""
    lines = "".join(f'<line x1="{x + i}" y1="{y + h}" x2="{x + i + h}" y2="{y}" stroke="{c}" stroke-width="1.5"/>'
                    for i in range(-h, w, 7))
    return f'<g><clipPath id="h{x}_{y}"><rect x="{x}" y="{y}" width="{w}" height="{h}"/></clipPath>' \
           f'<g clip-path="url(#h{x}_{y})">{lines}</g>{R(x, y, w, h, c, "none", 0, 1.5)}</g>'


# Illustrative times for the Q2 example, at a real weekly cutoff: days before c (< 0: seen after c, so masked)
CUT = "2026-09-12 13:00"  # c = t0 - 3 h, t0 = the Saturday 16:00 UTC start of the label week
AGE = {"u": 320, "pr": 12, "is": -2, "rp": 400, "ic": -3, "u2": 90, "ps": 9, "ps2": 3, "rp2": 150}
KS = [1, 2, 3, 5, 7, 14, 28, 56]
G = None  # upstream gap day (no data for any activity)
# u's activity per 24 h bin before c, most recent first; push bins 3 / 9 are ps' / ps, the open_pr bin 12 is pr
DAILY = {
    "open_pr":           [0, 0, 0, 0, 0, G, G, 0, 0, 0, 0, 0, 1, 0, 0, 0, G, G, G, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    "open_issue":        [0, 0, 0, 0, 0, G, G, 0, 0, 0, 0, 0, 0, 0, 0, 0, G, G, G, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "issue_comment":     [1, 0, 1, 0, 1, G, G, 1, 0, 2, 0, 1, 0, 0, 1, 0, G, G, G, 1, 0, 0, 2, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0],
    "pr_review":         [0, 0, 1, 0, 0, G, G, 1, 0, 0, 1, 0, 0, 0, 0, 0, G, G, G, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
    "pr_review_comment": [0, 0, 0, 0, 0, G, G, 0, 0, 0, 0, 0, 0, 0, 0, 0, G, G, G, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
    "push":              [1, 0, 0, 2, 1, G, G, 0, 0, 1, 3, 0, 1, 0, 0, 0, G, G, G, 2, 0, 1, 0, 0, 1, 0, 0, 0, 2, 0, 1, 0, 0, 1],
}
OLDER = {"open_pr": 2, "open_issue": 0, "issue_comment": 8, "pr_review": 4, "pr_review_comment": 1, "push": 6}  # days 29..56


def _counts():
    """48 counts: per activity, the sum over its K most recent observed days."""
    out = {}
    for a, d in DAILY.items():
        obs = [v for v in d if v is not None]
        out[a] = [sum(obs[:K]) for K in KS[:-1]] + [sum(obs[:28]) + OLDER[a]]
    return out


def temporal():
    """Q2's example graph at a weekly cutoff c: what is masked, and the row ages."""
    import math
    import pandas as pd
    W, H = 1776, 720
    c = pd.Timestamp(CUT)
    day = pd.Timedelta(days=1)
    late = {k for k, a in AGE.items() if a < 0}

    # (a) the Q2 graph at cutoff c: rows seen after c (and their edges) are left out
    body = title(10, 32, "(a) Graph at cutoff c")
    g, xy = rad_graph(330, 325, (80, 160, 240), 20, lambda xy: ring_edges(xy, 20, late))
    body += g
    for k in late:  # keep the colour, fade it
        body += f'<circle cx="{xy[k][0]:.0f}" cy="{xy[k][1]:.0f}" r="23" fill="white" fill-opacity="0.65"/>'
    off = {"u": (32, 6, "start"), "pr": (-26, -16, "end"), "is": (26, -16, "start"), "rp": (0, -30, "middle"),
           "ic": (0, -30, "middle"), "u2": (0, 40, "middle"), "ps": (-26, -18, "end"), "ps2": (0, 40, "middle"), "rp2": (0, 40, "middle")}
    for k, (dx, dy, anc) in off.items():
        body += T(f"{xy[k][0] + dx:.0f}", f"{xy[k][1] + dy + 6:.0f}", f"{c - AGE[k] * day:%Y-%m-%d}", 14, anc,
                  fill=FAINT if k in late else INK)
    # a short time axis under the graph
    ax0, ax1, d0, d1, ya = 40, 620, -28, 8, 655
    X = lambda d: ax0 + (d - d0) / (d1 - d0) * (ax1 - ax0)
    lw = 3 / 24  # the label week starts 3 h after c
    body += R(X(lw), ya - 24, X(lw + 7) - X(lw), 24, "none", tint(TYPE["Users"], .2), 0, 0)
    body += T((X(lw) + X(lw + 7)) / 2, ya - 30, "label week", 14, fill=MUTED)
    body += f'<line x1="{ax0}" x2="{ax1}" y1="{ya}" y2="{ya}" stroke="{INK}" stroke-width="1.5"/>'
    body += T(ax0 - 6, ya + 5, "←", 16, "end", fill=MUTED)
    for d in (-28, -21, -14, -7, 7):
        body += f'<line x1="{X(d):.0f}" x2="{X(d):.0f}" y1="{ya}" y2="{ya + 6}" stroke="{INK}"/>' + T(f"{X(d):.0f}", ya + 26, f"{c + d * day:%m/%d}", 14, fill=MUTED)
    for k, a in AGE.items():
        if a < 28:
            body += C(f"{X(-a):.0f}", ya, 7, TYPE[EX[k][0]], 2) + (
                f'<circle cx="{X(-a):.0f}" cy="{ya}" r="9" fill="white" fill-opacity="0.65"/>' if k in late else "")
    body += f'<line x1="{X(0):.0f}" x2="{X(0):.0f}" y1="{ya - 40}" y2="{ya + 8}" stroke="{NAVY}" stroke-width="2.2"/>'
    body += eq(f"{X(0):.0f}", ya + 54, [("c", 0), (f"! = {c:%m/%d %H:%M}  ( ", 0), ("t", 0), ("!0", 1), ("! − 3 h )", 0)], 19)

    # (b) row time -> age at c, at 4 time scales; concatenated with the row's own features
    body += title(700, 32, "(b) Row age → 4 time features")
    body += T(1766, 32, "⊕ = concatenate", 15, "end", fill=MUTED)
    k, a = "ps2", AGE["ps2"]
    col, x0 = TYPE["Pushes"], 720
    body += rowcard(k, x0 + CW / 2 - EX[k][1][0], 150 - EX[k][1][1])
    tw = 186
    body += table_card(x0, 252, "Time", [("created_at", f"{c - a * day:%Y-%m-%d}", ""), ("cutoff c", f"{c:%Y-%m-%d}", ""),
                                         ("Δt", f"{a} d", "PK")], MUTED, tw)
    scales = [("log(1+Δt)", math.log1p), ("e^−Δt", lambda d: math.exp(-d)), ("e^−Δt/7", lambda d: math.exp(-d / 7)),
              ("e^−Δt/30", lambda d: math.exp(-d / 30))]
    def lab(x, y, n, size=18, anchor="start"):  # a scale's name in math type
        if n.startswith("log"):
            return T(x, y, n, size - 3, anchor, fill=INK, font=SERIF, italic=True)
        base, _, sup = n.partition("^")
        return eq(x, y, [(base, 0), (sup, -1)], size, anchor)
    fx, ch, fw = x0 + 280, 32, 54
    g1, g2 = 150 - ch, 254  # tops of the two groups: own features (2), age features (4)
    body += P(f"M{x0 + CW + 4},150 H{fx - 6}", MUTED, 1.6) + P(f"M{x0 + tw + 4},{252 + CH + 2.5 * CR:.0f} H{fx - 6}", MUTED, 1.6)
    for j, (f, v) in enumerate([("one", 1), ("new_ref", 0)]):
        body += R(fx, g1 + ch * j, fw, ch, col, tint(col, .12 + .5 * v), 0, 1.5) + T(fx + fw / 2, g1 + ch * j + 22, str(v), 15)
        body += T(fx + fw + 10, g1 + ch * j + 21, f, 15, "start", fill=MUTED)
    for j, (n, f) in enumerate(scales):
        v = f(a)
        body += R(fx, g2 + ch * j, fw, ch, NAVY, tint(NAVY, .1 + .45 * min(v / 3 if j == 0 else v, 1)), 0, 1.5)
        body += T(fx + fw / 2, g2 + ch * j + 22, f"{v:.2f}", 15) + lab(fx + fw + 10, g2 + ch * j + 21, n)
    body += brace(fx + 150, g1 + 2, g1 + 2 * ch - 2, "2 dim") + brace(fx + 150, g2 + 2, g2 + 4 * ch - 2, "4 dim")
    yo = (g1 + 2 * ch + g2) / 2
    body += T(fx + fw / 2, yo + 10, "⊕", 28, fill=MUTED)
    body += eq(fx - 14, yo + 8, [("x", 0, col), (SHORT[k], 1, col)], 22, "end")
    px = fx + 290
    body += P(f"M{fx + fw / 2 + 16},{yo} H{px - 6}", MUTED, 1.6)
    body += projector(px, yo, TSHORT[EX[k][0]])
    sx = px + 150
    body += P(f"M{px + 84},{yo} H{sx - 6}", MUTED, 1.6)
    body += vec(sx, yo - 66, 6, col, 22) + brace(sx + 28, yo - 64, yo + 64, "64 dim") + eq(sx + 11, yo + 100, h(k, 0), 22)
    # the 4 scales on one plot; this row's age marked with its values
    dmax, gx, gy, gw, gh, top_v = 30, 790, 400, 860, 285, 3.5
    Y = lambda v: gy + gh - v / top_v * gh
    body += f'<line x1="{gx}" x2="{gx + gw}" y1="{gy + gh}" y2="{gy + gh}" stroke="{INK}" stroke-width="1.5"/>'
    body += f'<line x1="{gx}" x2="{gx}" y1="{gy}" y2="{gy + gh}" stroke="{INK}" stroke-width="1.5"/>'
    for d in (0, 7, 14, 30):
        body += f'<line x1="{gx + d / dmax * gw}" x2="{gx + d / dmax * gw}" y1="{gy + gh}" y2="{gy + gh + 6}" stroke="{INK}"/>' + T(gx + d / dmax * gw, gy + gh + 24, str(d), 14, fill=MUTED)
    body += T(gx + gw + 14, gy + gh + 5, "Δt (days)", 14, "start", fill=MUTED)
    for v in range(4):
        body += T(gx - 8, Y(v) + 5, str(v), 14, "end", fill=MUTED)
        if v:
            body += f'<line x1="{gx}" x2="{gx + gw}" y1="{Y(v)}" y2="{Y(v)}" stroke="{RULE}" stroke-width="1"/>'
    xa = gx + a / dmax * gw
    body += f'<line x1="{xa:.0f}" x2="{xa:.0f}" y1="{gy}" y2="{gy + gh}" stroke="{FAINT}" stroke-dasharray="4 4"/>'
    places = {"log(1+Δt)": (18, 2.45), "e^−Δt": (5.5, .12), "e^−Δt/7": (10.5, .42), "e^−Δt/30": (21, .66)}
    for (n, f), cc in zip(scales, ["#16407a", "#86b6ef", "#3987e5", "#1c5cab"]):
        pts = " ".join(f"{gx + d / dmax * gw:.1f},{Y(f(d)):.1f}" for d in [i / 8 for i in range(dmax * 8 + 1)])
        body += f'<polyline points="{pts}" fill="none" stroke="{cc}" stroke-width="1.8"{" stroke-dasharray=" + chr(34) + "8 5" + chr(34) if n.startswith("log") else ""}/>'
        body += C(f"{xa:.0f}", f"{Y(f(a)):.0f}", 6, NAVY, 2, "white")
        dx, dy = {"log(1+Δt)": (-10, -8), "e^−Δt": (10, -8), "e^−Δt/7": (10, 18), "e^−Δt/30": (10, -8)}[n]
        body += T(f"{xa + dx:.0f}", f"{Y(f(a)) + dy:.0f}", f"{f(a):.2f}", 14, "end" if dx < 0 else "start", "bold", NAVY,
                  extra='stroke="white" stroke-width="4" paint-order="stroke"')
        ld, lv = places[n]
        body += lab(gx + ld / dmax * gw, Y(lv), n, 17)
    save("fig_temporal", W, H, body)


def counts():
    """u's daily activity before c (gap days skipped) -> 6 x 8 counts -> flattened, joined to h_u^(3), into the head."""
    import math
    import pandas as pd
    W, H = 1776, 660
    c, day = pd.Timestamp(CUT), pd.Timedelta(days=1)
    body = title(10, 32, "(a) Daily activity before c")
    acts = list(DAILY)
    n = len(DAILY["push"])
    shade = lambda v: tint(TYPE["Pushes"], .06 + .25 * math.log1p(v))
    # (left top) one row per activity, one column per day: oldest left, newest right at c
    mx, my, cw, rh = 175, 84, 26, 24
    xr = mx + n * cw  # right edge = c
    for i, a in enumerate(acts):
        body += T(mx - 10, my + i * rh + 17, a, 14, "end", fill=MUTED)
    for b in range(n):
        x = xr - (b + 1) * cw
        if b % 7 == 6:
            body += T(x + cw / 2, my + 6 * rh + 20, f"{c - (b + 1) * day:%m/%d}", 13, fill=MUTED)
        if DAILY["push"][b] is None:
            body += hatch(x, my, cw, 6 * rh)
            continue
        for i, a in enumerate(acts):
            v = DAILY[a][b]
            body += R(x, my + i * rh, cw, rh, "white", shade(v), 0, 1)
            if v:
                body += T(x + cw / 2, my + i * rh + 17, str(v), 13)
    body += f'<line x1="{xr + 3}" x2="{xr + 3}" y1="{my - 8}" y2="{my + 6 * rh + 8}" stroke="{NAVY}" stroke-width="2.2"/>'
    body += T(xr + 12, my + 3 * rh + 7, "c", 22, "start", fill=NAVY, font=SERIF, italic=True)
    body += T(mx - 10, my + 6 * rh + 20, "⋯", 16, "end", fill=MUTED)
    ok = [b for b, v in enumerate(DAILY["push"]) if v is not None]
    for j, K in enumerate([7, 14, 28]):
        xb, y = xr - (ok[K - 1] + 1) * cw + 2, my + 6 * rh + 40 + 22 * j
        body += f'<path d="M{xb},{y - 6} V{y} H{xr - 2} V{y - 6}" fill="none" stroke="{NAVY}" stroke-width="2"/>'
        body += T(xb - 8, y + 5, f"K = {K}", 14, "end", "bold", NAVY)
    # (left bottom) the 6 x 8 count matrix
    cnt = _counts()
    cs, gy = 34, 394
    gx = mx
    body += P(f"M{gx + 4 * cs},{my + 6 * rh + 96} V{gy - 30}", MUTED, 1.6)
    for j, K in enumerate(KS):
        hl = K in (7, 14, 28)
        body += T(gx + j * cs + cs / 2, gy - 10, str(K), 14, fill=NAVY if hl else MUTED, weight="bold" if hl else "normal")
    body += T(gx - 10, gy - 10, "K", 15, "end", fill=MUTED, font=SERIF, italic=True)
    for i, a in enumerate(acts):
        body += T(gx - 10, gy + i * cs + 23, a, 14, "end", fill=MUTED)
        for j, v in enumerate(cnt[a]):
            body += R(gx + j * cs, gy + i * cs, cs, cs, "white", shade(v), 0, 1)
            body += T(gx + j * cs + cs / 2, gy + i * cs + 23, str(v), 14, fill=INK if v else FAINT)
    body += T(gx + 4 * cs, gy + 6 * cs + 28, "6 activities × 8 K = 48 counts", 15, fill=MUTED)
    # (right) flatten, concatenate with the graph embedding, predict
    sep = 1120
    body += vsep(sep, 60, H - 20)
    body += title(10, 352, "(b) Gap-aware counts") + title(sep + 20, 32, "(c) Prediction head")
    cx, cy = 1230, gy + 3 * cs - 120  # n_u is centred on the count matrix
    nmid = gy + 3 * cs
    body += P(f"M{gx + 8 * cs + 14},{nmid} H{cx - 8}", MUTED, 1.6) + T((gx + 8 * cs + sep) / 2, nmid - 10, "flatten", 15, fill=MUTED)
    body += vec(cx, cy - 26 - 132, 6, TYPE["Users"], 22) + brace(cx + 28, cy - 156, cy - 28, "64 dim")
    body += eq(cx - 10, cy - 86, h("u", 3, INK), 22, "end")
    body += T(cx + 11, cy + 10, "⊕", 28, fill=MUTED)
    nc = [.2, .5, .1, .35, .6, .15, .45, .3]
    body += "".join(R(cx, nmid - 88 + 22 * i, 22, 22, TYPE["Pushes"], tint(TYPE["Pushes"], nc[i]), 0, 1.2) for i in range(8))
    body += brace(cx + 28, nmid - 86, nmid + 86, "48 dim") + eq(cx - 10, nmid - 40, [("n", 0), ("u", 1)], 22, "end")
    mx2 = cx + 150
    body += P(f"M{cx + 26},{cy} H{mx2 - 6}", MUTED, 1.6)
    body += f'<path d="M{mx2},{cy - 55} L{mx2 + 80},{cy - 30} V{cy + 30} L{mx2},{cy + 55} Z" fill="{MOD}" stroke="{MUTED}" stroke-width="1.6"/>'
    body += T(mx2 + 40, cy + 7, "MLP", 19, weight="bold")
    ox = mx2 + 140
    body += P(f"M{mx2 + 84},{cy} H{ox - 6}", MUTED, 1.6)
    yshade = [.7, .25, .5, .15, .1, .8]
    for i, a in enumerate(acts):
        y = cy - 3 * 30 + 30 * i
        body += R(ox, y, 28, 28, NAVY, tint(NAVY, yshade[i]), 0, 1.5) + T(ox + 38, y + 19, a, 14, "start", fill=MUTED)
    body += eq(ox + 14, cy - 3 * 30 - 14, [("ŷ", 0), ("u", 1)], 22)
    save("fig_counts", W, H, body)


# ---------------------------------------------------------------- Q3: drift handling
def drift():
    import pandas as pd
    from figures.plots import SUMMER, eval_starts, rates, results, span
    r = rates()  # % of eligible users per week; NaN = activity unscored that week (upstream gap)
    W, H = 1728, 520
    acts = list(r.columns[:5])  # push is unscored in every eval week
    # (a) base rates over the year, with the two training stages under the same time axis
    body = title(10, 32, "(a) Weekly positive rate")
    ax, ay, aw, ah, top = 80, 70, 760, 330, 30.0
    wk = list(r.index)
    X = lambda w: ax + (w - wk[0]).days / (wk[-1] - wk[0]).days * aw
    Y = lambda v: ay + ah - v / top * ah
    body += R(X(SUMMER[0]), ay, X(SUMMER[1]) - X(SUMMER[0]), ah, "none", "#f1f2f5", 0, 0)
    body += T((X(SUMMER[0]) + X(SUMMER[1])) / 2, ay + 22, "summer upstream collapse", 16, fill=MUTED, italic=True)
    ev0 = eval_starts()[0]
    body += R(X(ev0) - 8, ay, X(wk[-1]) - X(ev0) + 16, ah, "none", tint("#eb6834", .15), 0, 0)
    for v in (0, 10, 20, 30):
        body += f'<line x1="{ax}" x2="{ax + aw}" y1="{Y(v)}" y2="{Y(v)}" stroke="{RULE}" stroke-width="1"/>' + T(ax - 10, Y(v) + 5, f"{v}%", 15, "end", fill=MUTED)
    for m in range(2, 11):
        d = pd.Timestamp(f"2026-{m:02d}-01")
        body += T(X(d), ay + ah + 22, d.strftime("%b"), 15, fill=MUTED)
    for a in acts[::-1]:
        main = a == "open_pr"
        segs, cur = [], []
        for w, v in r[a].items():
            if pd.isna(v):
                segs, cur = segs + [cur], []
            else:
                cur.append(f"{X(w):.1f},{Y(v):.1f}")
        for sg in segs + [cur]:
            if len(sg) > 1:
                body += f'<polyline points="{" ".join(sg)}" fill="none" stroke="{TYPE["Users"] if main else "#b9bdc7"}" stroke-width="{3 if main else 1.8}"/>'
    w9 = r.open_pr[r.index >= SUMMER[1]].idxmax()  # the odd post-summer week a short threshold window chases
    k = r.open_pr[w9] / r.open_pr[r.index >= ev0].mean()
    body += C(X(w9), Y(r.open_pr[w9]), 6, TYPE["Users"], 2, "white")
    body += T(X(w9), Y(r.open_pr[w9]) - 16, f"{w9:%m/%d}: {r.open_pr[w9]:.0f}% (≈{k:.0f}× eval)", 15, fill=INK)
    body += T(X(wk[2]) + 4, Y(r.open_pr.iloc[2]) - 12, "open_pr", 16, "start", "bold", TYPE["Users"])
    body += T(X(wk[0]) + 4, Y(6), "other 4 scored activities", 15, "start", fill=MUTED)
    body += T(X(ev0) + 20, ay - 8, "eval", 15, fill="#c4521f", weight="bold")

    # (b) per-activity threshold window: the 8 newest scored weeks before the eval weeks
    x0 = 920
    body += title(x0, 32, "(b) Threshold window per activity")
    cols = [w for w in wk if w >= pd.Timestamp("2026-06-01")]
    cw, gx, gy, rh = 28, x0 + 165, 80, 40
    for i, a in enumerate(r.columns):
        y = gy + rh * i
        body += T(gx - 12, y + 25, a, 15, "end")
        train = [w for w in cols if w < ev0 and not pd.isna(r.at[w, a])]
        pick = set(train[-8:])
        for j, w in enumerate(cols):
            x = gx + cw * j
            if pd.isna(r.at[w, a]):
                body += hatch(x + 2, y + 4, cw - 4, rh - 8)
            elif w >= ev0:
                body += R(x + 2, y + 4, cw - 4, rh - 8, "#eb6834", tint("#eb6834", .35), 3, 1.5)
            else:
                body += R(x + 2, y + 4, cw - 4, rh - 8, TYPE["Users"] if w in pick else RULE,
                          TYPE["Users"] if w in pick else "white", 3, 1.5)
    for j, w in enumerate(cols):
        if w.day <= 7:
            body += T(gx + cw * j + cw / 2, gy + rh * 6 + 22, w.strftime("%b"), 15, fill=MUTED)
    j9 = cols.index(w9)
    body += f'<rect x="{gx + cw * j9}" y="{gy - 6}" width="{cw}" height="{rh * 6 + 10}" fill="none" stroke="{INK}" stroke-width="1.5" stroke-dasharray="4 3"/>'
    body += T(gx + cw * j9 + cw / 2, gy - 12, f"{w9:%m/%d}", 14, fill=INK)
    ly = gy + rh * 6 + 54
    body += R(x0, ly - 15, 22, 18, TYPE["Users"], TYPE["Users"], 3, 1.5) + T(x0 + 30, ly, "used for the threshold", 15, "start", fill=MUTED)
    body += hatch(x0 + 210, ly - 15, 22, 18) + T(x0 + 240, ly, "unscored (gap)", 15, "start", fill=MUTED)
    body += R(x0 + 370, ly - 15, 22, 18, "#eb6834", tint("#eb6834", .35), 3, 1.5) + T(x0 + 400, ly, "eval weeks", 15, "start", fill=MUTED)
    body += eq(x0, ly + 40, [("τ", 0), ("a", 1), ("! = argmax", 0), ("τ", 1), ("! F1", 0), ("a", 1), ("!(τ) pooled over that activity’s 8 newest scored weeks", 0)], 21, "start")
    # small result table
    ty = ly + 76
    body += T(x0, ty, "window", 15, "start", "bold", MUTED)
    ft = "gnn + recent fine-tune"
    m = {f: results(f).groupby("variant").score.mean() for f in ("exp", "hp")}
    tab = [(f"{n} weeks", *(f"{m[f][ft if n == 8 else f'{ft}, thresholds from {n} weeks']:.3f}" for f in ("exp", "hp"))) for n in (2, 4, 8)]
    for k, (n, e, h2) in enumerate(tab):
        xx = x0 + 210 + 150 * k
        body += T(xx, ty, n, 15, weight="bold", fill=NAVY if n == "8 weeks" else MUTED)
        body += T(xx, ty + 24, e, 17, weight="bold" if n == "8 weeks" else "normal")
        body += T(xx, ty + 48, h2, 17, weight="bold" if n == "8 weeks" else "normal")
    body += T(x0, ty + 24, f"eval {span(eval_starts())}", 15, "start", fill=MUTED) + T(x0, ty + 48, f"2nd check {span(eval_starts(skip=3))}", 15, "start", fill=MUTED)
    save("fig_drift", W, H, body)


# ---------------------------------------------------------------- Q4: framework
MINI = [  # a small heterogeneous graph: (x, y, table) in a 0..1 box, and edges
    (.12, .2, "Users"), (.5, .1, "PullRequests"), (.85, .25, "Repositories"), (.3, .5, "PRReviews"),
    (.65, .45, "PRReviewComments"), (.15, .85, "Pushes"), (.55, .8, "Issues"), (.88, .75, "IssueComments"), (.9, .5, "Users")]
MINI_E = [(0, 1), (1, 2), (3, 1), (3, 0), (4, 1), (4, 3), (5, 0), (5, 2), (6, 2), (7, 6), (7, 8), (4, 8), (6, 0)]


def mini(x, y, w, h, upto=9, r=10):
    out = "".join(f'<line x1="{x + MINI[a][0] * w:.0f}" y1="{y + MINI[a][1] * h:.0f}" x2="{x + MINI[b][0] * w:.0f}" '
                  f'y2="{y + MINI[b][1] * h:.0f}" stroke="#b9bdc7" stroke-width="2"/>' for a, b in MINI_E if a < upto and b < upto)
    return out + "".join(C(f"{x + px * w:.0f}", f"{y + py * h:.0f}", r, TYPE[t], 2) for px, py, t in MINI[:upto])


def stage(x, w, n, name, y=50, h=480):
    return (R(x, y, w, h, RULE, "#f7f8fa", 14, 1.5) + C(x + 26, y + 30, 15, NAVY, 0, NAVY)
            + T(x + 26, y + 36, str(n), 17, weight="bold", fill="white") + T(x + 50, y + 37, name, 20, "start", "bold", NAVY))


def framework():
    W, H = 1728, 570
    Y0, SH = 4, 562  # stage boxes span the whole figure height
    P1, P2, P3, P4 = (0, 370), (400, 360), (790, 560), (1380, 348)
    body = "".join(stage(x, w, i + 1, nm, Y0, SH) for i, ((x, w), nm) in enumerate(
        zip((P1, P2, P3, P4), ("Relational DB → graph", "Weekly snapshots", "Relational GNN", "Thresholds → CSV"))))
    mid = 285
    for a, b in [(P1, P2), (P2, P3), (P3, P4)]:
        body += P(f"M{a[0] + a[1] + 2},{mid} H{b[0] - 2}", NAVY, 3)
    # 1: all 8 tables -> one graph
    tabs = ["Users", "Repositories", "Issues", "PullRequests", "PRReviews", "PRReviewComments", "IssueComments", "Pushes"]
    for i, t in enumerate(tabs):
        y = 74 + 56 * i
        body += R(20, y, 112, 40, TYPE[t], "white", 5, 1.5) + R(20, y, 112, 13, TYPE[t], TYPE[t], 5, 0)
        body += "".join(f'<line x1="28" x2="124" y1="{y + 21 + 7 * k}" y2="{y + 21 + 7 * k}" stroke="{RULE}" stroke-width="2"/>' for k in range(3))
    body += P(f"M140,{mid} H176", MUTED, 2.5)
    body += mini(186, 200, 172, 162, r=11)  # same aspect as the stage-2 snapshots
    body += T(185, 542, "row → node, FK → edge", 17, fill=INK)
    # 2: one snapshot per weekly cutoff, plus the recent counts
    for k, (dx, upto, lab) in enumerate([(40, 6, "c_t−2"), (20, 7, "c_t−1"), (0, 9, "c_t")]):
        x, y = 418 + dx, 78 + 40 - dx
        body += R(x, y, 210, 200, NAVY if k == 2 else FAINT, "white", 10, 2 if k == 2 else 1.5)
        body += mini(x + 15, y + 16, 180, 168, upto, 9)
        body += eq(x + 216, y + 14, [("c", 0), (lab.split("_")[1], 1)], 18, "start")
    body += T(418, 352, "rows seen before c, aged at c", 17, "start", fill=INK)
    body += grid(430, 378, 6, 8, TYPE["Users"], 13) + eq(560, 412, [("x", 0), ("u", 1)], 22, "start") + T(560, 438, "48 counts", 15, "start", fill=MUTED)
    body += eq(418, 510, [("y", 0), ("u", 1), ("! : next 7 days, 6 activities", 0)], 18, "start")
    # 3: the network (drawn 1.03x) and its loss
    net = ""
    x = 0
    net += R(x, 140, 92, 140, NAVY, "white", 8, 2) + T(x + 46, 200, "Linear", 16, weight="bold") + T(x + 46, 222, "per type", 14, fill=MUTED)
    net += P(f"M{x + 92},{210} H{x + 122}", MUTED, 2)
    for k in range(3):
        net += R(x + 126 + 10 * (2 - k), 130 + 10 * k, 120, 140, NAVY, tint(TYPE["Users"], .12 + .1 * k), 8, 2)
    net += T(x + 186, 205, "HeteroConv", 16, weight="bold") + T(x + 186, 228, "× 3, residual", 14, fill=MUTED)
    net += P(f"M{x + 268},{210} H{x + 296}", MUTED, 2)
    net += vec(x + 300, 150, 6, TYPE["Users"], 18) + eq(x + 309, 280, [("h", 0), ("u", 1)], 20)
    net += grid(x + 330, 300, 6, 8, TYPE["Users"], 9) + eq(x + 366, 375, [("x", 0), ("u", 1)], 20)
    cat = (x + 368, 210)
    net += P(f"M{x + 320},{204} H{cat[0] - 18}", MUTED, 2) + P(f"M{x + 366},{298} V{cat[1] + 18}", MUTED, 2)
    net += f'<circle cx="{cat[0]}" cy="{cat[1]}" r="16" fill="white" stroke="{INK}" stroke-width="2"/>' + T(cat[0], cat[1] + 6, "‖", 18)
    mx = cat[0] + 36
    net += P(f"M{cat[0] + 16},{cat[1]} H{mx - 3}", MUTED, 2)
    net += f'<path d="M{mx},{cat[1] - 42} L{mx + 56},{cat[1] - 24} V{cat[1] + 24} L{mx},{cat[1] + 42} Z" fill="{tint(NAVY, .1)}" stroke="{NAVY}" stroke-width="2"/>'
    net += T(mx + 28, cat[1] + 6, "MLP", 16, weight="bold")
    net += P(f"M{mx + 56},{cat[1]} H{mx + 80}", MUTED, 2)
    net += vec(mx + 84, cat[1] - 54, 6, "#eb6834", 18) + eq(mx + 93, cat[1] + 76, [("ŷ", 0), ("u", 1)], 20)
    body += f'<g transform="translate(812,-6) scale(1.03)">{net}</g>'
    body += R(812, 432, 516, 96, RULE, "white", 10, 1.5)
    body += T(830, 470, "Loss: BCE on scored (user, activity) pairs", 17, "start", "bold")
    body += T(830, 502, "Adam, lr 10⁻³, 64 channels, 15 epochs", 17, "start", fill=MUTED)
    # 4: per-activity thresholds and the output file
    x = 1400
    acts = ["open_pr", "open_issue", "issue_comment", "pr_review", "pr_review_comm.", "push"]
    probs = [.62, .18, .41, .27, .08, .74]
    taus = [.22, .2, .3, .25, .15, .42]
    for i, (a, pr, tau) in enumerate(zip(acts, probs, taus)):
        y = 84 + 48 * i
        body += T(x + 118, y + 17, a, 15, "end", fill=MUTED)
        body += R(x + 126, y, 120, 24, RULE, "white", 3, 1) + R(x + 126, y, 120 * pr, 24, "#eb6834", tint("#eb6834", .45), 3, 0)
        body += f'<line x1="{x + 126 + 120 * tau}" x2="{x + 126 + 120 * tau}" y1="{y - 5}" y2="{y + 29}" stroke="{NAVY}" stroke-width="2.5"/>'
        body += T(x + 262, y + 19, "1" if pr > tau else "0", 18, "start", "bold", NAVY if pr > tau else FAINT)
    body += eq(x + 126 + 120 * .42, 384, [("τ", 0), ("a", 1)], 20) + T(x + 154, 414, "best F1 per activity", 16, fill=INK)
    body += R(x, 432, 308, 96, NAVY, "white", 8, 2)
    body += T(x + 154, 472, "output_XXX.csv", 17, weight="bold")
    body += T(x + 154, 502, "4,465 test users × 6 activities", 16, fill=MUTED)
    save("fig_framework", W, H, body)


# ---------------------------------------------------------------- Q4: time-based validation
def protocol():
    import pandas as pd
    from data import TEST_START
    from figures.plots import eval_starts, results, weeks as labelled
    W, H = 1728, 330
    lab = [w[0] for w in labelled()]
    weeks = list(pd.date_range(lab[0], TEST_START, freq="7D"))

    def res(f):
        m = results(f).groupby("variant").score.mean()
        return f"{m['gnn']:.3f}  (rule {m['baseline last-7-days >= 1']:.3f})"
    runs = [("Final run", lab[-1], None, weeks[-1], "predicts 11/22–11/28 (TW)"),
            ("Eval", lab[-1], eval_starts(), None, res("exp")),
            ("2nd check", lab[-1], eval_starts(skip=3), None, res("hp"))]
    cw, gx, gy, rh = 29, 150, 50, 56
    ORANGE, GREEN = "#eb6834", "#1baf7a"
    body = T(gx + cw * len(weeks) + 24, gy - 14, "score", 16, "start", "bold", MUTED)
    for i, (name, last, val, test, res) in enumerate(runs):
        y = gy + rh * i
        body += T(gx - 14, y + 31, name, 18, "end", "bold" if i == 0 else "normal")
        train = [w for w in weeks if w <= last and (val is None or w < val[0])]
        for j, w in enumerate(weeks):
            x = gx + cw * j
            if w == test:
                body += R(x + 2, y + 8, cw - 4, rh - 16, GREEN, tint(GREEN, .5), 3, 1.5)
            elif val is not None and w in val:
                body += R(x + 2, y + 8, cw - 4, rh - 16, ORANGE, tint(ORANGE, .45), 3, 1.5)
            elif w in train:
                body += R(x + 2, y + 8, cw - 4, rh - 16, NAVY, tint(NAVY, .14), 3, 1.2)
                if w in train[-8:]:
                    body += C(x + cw / 2, y + rh / 2, 4.5, NAVY, 0, NAVY)
            else:
                body += R(x + 2, y + 8, cw - 4, rh - 16, RULE, "white", 3, 1.2)
        body += T(gx + cw * len(weeks) + 24, y + 33, res, 18, "start", "bold" if i else "normal", INK if i else MUTED)
    for j, w in enumerate(weeks):
        if w.day <= 7:
            body += T(gx + cw * j + cw / 2, gy + rh * 3 + 20, w.strftime("%b"), 15, fill=MUTED)
    ly = gy + rh * 3 + 62
    items = [(tint(NAVY, .14), NAVY, "train (15 epochs)"), (tint(ORANGE, .45), ORANGE, "validation weeks"), (tint(GREEN, .5), GREEN, "test week"), ("white", RULE, "not used")]
    x = gx
    for f, c, lab in items:
        body += R(x, ly - 16, 22, 22, c, f, 3, 1.5) + T(x + 30, ly, lab, 16, "start", fill=MUTED)
        x += 60 + 9 * len(lab)
    body += C(x + 6, ly - 5, 4.5, NAVY, 0, NAVY) + T(x + 18, ly, "threshold weeks (per activity: its 8 newest scored)", 16, "start", fill=MUTED)
    save("fig_protocol", W, H, body)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    schema()
    table_to_graph()
    graph_to_embed()
    graph_relation()
    temporal()
    counts()
    drift()
    framework()
    protocol()
    print("wrote", sorted(p.name for p in OUT.glob("fig_*")))
