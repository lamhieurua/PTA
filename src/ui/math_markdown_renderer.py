"""
Trình kết xuất Markdown & Công thức Toán học LaTeX ngoại tuyến cho QTextBrowser (PyQt6).

Tính năng chính:
1. Tách riêng các khối mã (```...```, `...`) và khối toán học ($$...$$, \\[...\\], \\(...\\), $...$)
   TRƯỚC khi phân tích cú pháp Markdown (* / _ / # / bảng), loại bỏ hoàn toàn lỗi rách font và
   in nghiêng nhầm do dấu gạch dưới (_) trong $r_{inv}$, $L_f$, $k \\cdot h$.
2. Kết xuất hai tầng 100% ngoại tuyến:
   - Biểu thức hiển thị (Display Math) có phân số/căn/tích phân phức tạp: dùng matplotlib.mathtext
     tạo ảnh PNG trong suốt HiDPI (có bộ nhớ đệm LRU) khớp màu nền sáng/tối, tự dự phòng về bảng
     phân số HTML căn giữa nếu gặp ký tự tiếng Việt trong \\text{...}.
   - Biểu thức nội dòng (Inline Math): chuyển đổi ký hiệu Hy Lạp, chỉ số dưới/trên (<sub>/<sup>),
     phân số gọn, dùng họ phông chữ chuẩn toán học "Cambria Math", "Segoe UI Symbol".
"""

from __future__ import annotations

import base64
import html
import io
import re
import struct
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

_MATH_PNG_CACHE: "OrderedDict[Tuple[str, str, int], Tuple[str, int, int]]" = OrderedDict()
_MAX_PNG_CACHE = 256

# Bảng ánh xạ lệnh LaTeX sang ký tự Unicode chuẩn toán học
_LATEX_SYMBOLS: Dict[str, str] = {
    "Delta": "Δ",
    "delta": "δ",
    "Phi": "Φ",
    "phi": "φ",
    "varphi": "φ",
    "mu": "μ",
    "omega": "ω",
    "Omega": "Ω",
    "lambda": "λ",
    "Lambda": "Λ",
    "eta": "η",
    "sigma": "σ",
    "Sigma": "Σ",
    "rho": "ρ",
    "tau": "τ",
    "pi": "π",
    "Pi": "Π",
    "kappa": "κ",
    "gamma": "γ",
    "Gamma": "Γ",
    "alpha": "α",
    "beta": "β",
    "theta": "θ",
    "Theta": "Θ",
    "varepsilon": "ε",
    "epsilon": "ε",
    "psi": "ψ",
    "Psi": "Ψ",
    "xi": "ξ",
    "nu": "ν",
    "zeta": "ζ",
    "chi": "χ",
    "cdot": "·",
    "times": "×",
    "div": "÷",
    "pm": "±",
    "mp": "∓",
    "approx": "≈",
    "simeq": "≃",
    "cong": "≅",
    "equiv": "≡",
    "propto": "∝",
    "neq": "≠",
    "ne": "≠",
    "leq": "≤",
    "le": "≤",
    "geq": "≥",
    "ge": "≥",
    "ll": "≪",
    "gg": "≫",
    "infty": "∞",
    "rightarrow": "→",
    "to": "→",
    "leftarrow": "←",
    "Rightarrow": "⇒",
    "Leftrightarrow": "⇔",
    "partial": "∂",
    "nabla": "∇",
    "sum": "∑",
    "prod": "∏",
    "int": "∫",
    "prime": "′",
    "ast": "∗",
    "degree": "°",
    "circ": "°",
    "ln": "ln",
    "log": "log",
    "exp": "exp",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "max": "max",
    "min": "min",
    "lim": "lim",
    "sup": "sup",
    "inf": "inf",
    "quad": "  ",
    "qquad": "    ",
}

_COMPLEX_DISPLAY_COMMANDS = ("\\frac", "\\dfrac", "\\tfrac", "\\sqrt", "\\sum", "\\int", "\\prod")


def _extract_brace_group(text: str, start_idx: int) -> Tuple[str, int]:
    """Đọc nội dung nằm trong cặp `{...}` bắt đầu tại `start_idx`, hỗ trợ lồng ngoặc."""
    n = len(text)
    if start_idx >= n or text[start_idx] != "{":
        return "", start_idx
    depth = 0
    pos = start_idx
    content_start = start_idx + 1
    while pos < n:
        ch = text[pos]
        if ch == "\\" and pos + 1 < n:
            pos += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[content_start:pos], pos + 1
        pos += 1
    return text[content_start:], n


def _extract_subscript_or_sup(text: str, start_idx: int) -> Tuple[str, int]:
    """Đọc phần tử đứng ngay sau `_` hoặc `^` (nhóm `{...}`, lệnh `\\cmd`, hoặc 1 ký tự)."""
    n = len(text)
    pos = start_idx
    while pos < n and text[pos] == " ":
        pos += 1
    if pos >= n:
        return "", pos
    if text[pos] == "{":
        return _extract_brace_group(text, pos)
    if text[pos] == "\\":
        end = pos + 1
        while end < n and text[end].isalpha():
            end += 1
        if end == pos + 1 and end < n:
            end += 1
        return text[pos:end], end
    return text[pos], pos + 1


def _strip_sizing_wrappers(expr: str) -> str:
    """Loại bỏ các từ khóa điều chỉnh kích thước ngoặc LaTeX không cần hiển thị thô."""
    out = expr.replace("\\left", "").replace("\\right", "")
    for cmd in ("\\biggl", "\\biggr", "\\Bigl", "\\Bigr", "\\bigl", "\\bigr", "\\Big", "\\big"):
        out = out.replace(cmd, "")
    return out


def _convert_latex_inner(expr: str, allow_stacked_frac: bool = False, accent_color: str = "#7dd3fc") -> str:
    """Chuyển đổi đệ quy biểu thức LaTeX sang HTML Unicode sạch chuẩn Cambria Math."""
    s = _strip_sizing_wrappers(expr.strip())
    out: List[str] = []
    i = 0
    n = len(s)

    while i < n:
        ch = s[i]

        if ch == "\\":
            if i + 1 < n and not s[i + 1].isalpha():
                nxt = s[i + 1]
                if nxt in (",", ";", ":", " ", "!"):
                    out.append("&nbsp;" if nxt in (";", " ") else "")
                elif nxt == "%":
                    out.append("%")
                elif nxt in ("{", "}", "$", "_"):
                    out.append(html.escape(nxt))
                elif nxt == "\\":
                    out.append("<br/>")
                else:
                    out.append(html.escape(nxt))
                i += 2
                continue

            j = i + 1
            while j < n and s[j].isalpha():
                j += 1
            cmd = s[i + 1:j]

            # Nhóm định dạng chữ thẳng / đậm trong công thức
            if cmd in ("text", "mathrm", "textrm", "mbox"):
                while j < n and s[j] == " ":
                    j += 1
                if j < n and s[j] == "{":
                    grp, j = _extract_brace_group(s, j)
                    out.append(
                        f'<span style="font-style: normal; font-family: \'Segoe UI\', sans-serif;">'
                        f'{html.escape(grp)}</span>'
                    )
                    i = j
                    continue
            if cmd in ("textbf", "mathbf", "boldsymbol"):
                while j < n and s[j] == " ":
                    j += 1
                if j < n and s[j] == "{":
                    grp, j = _extract_brace_group(s, j)
                    inner = _convert_latex_inner(grp, allow_stacked_frac=False, accent_color=accent_color)
                    out.append(f'<b style="font-style: normal;">{inner}</b>')
                    i = j
                    continue
            if cmd in ("mathit", "emph"):
                while j < n and s[j] == " ":
                    j += 1
                if j < n and s[j] == "{":
                    grp, j = _extract_brace_group(s, j)
                    inner = _convert_latex_inner(grp, allow_stacked_frac=False, accent_color=accent_color)
                    out.append(f"<i>{inner}</i>")
                    i = j
                    continue

            # Phân số
            if cmd in ("frac", "dfrac", "tfrac"):
                while j < n and s[j] == " ":
                    j += 1
                num_raw, j = _extract_brace_group(s, j) if j < n and s[j] == "{" else _extract_subscript_or_sup(s, j)
                while j < n and s[j] == " ":
                    j += 1
                den_raw, j = _extract_brace_group(s, j) if j < n and s[j] == "{" else _extract_subscript_or_sup(s, j)
                num_html = _convert_latex_inner(num_raw, allow_stacked_frac=False, accent_color=accent_color)
                den_html = _convert_latex_inner(den_raw, allow_stacked_frac=False, accent_color=accent_color)
                if allow_stacked_frac:
                    out.append(
                        '<table border="0" cellpadding="2" cellspacing="0" align="center" '
                        'style="margin: 2px auto; border-collapse: collapse;">'
                        f'<tr><td align="center" style="border-bottom: 1.5px solid currentColor; padding: 1px 8px;">{num_html}</td></tr>'
                        f'<tr><td align="center" style="padding: 2px 8px;">{den_html}</td></tr>'
                        "</table>"
                    )
                else:
                    out.append(f"({num_html}) / ({den_html})")
                i = j
                continue

            # Căn thức
            if cmd == "sqrt":
                while j < n and s[j] == " ":
                    j += 1
                rad_idx = ""
                if j < n and s[j] == "[":
                    end_br = s.find("]", j + 1)
                    if end_br != -1:
                        rad_idx = f"<sup>{html.escape(s[j + 1:end_br])}</sup>"
                        j = end_br + 1
                while j < n and s[j] == " ":
                    j += 1
                body_raw, j = _extract_brace_group(s, j) if j < n and s[j] == "{" else _extract_subscript_or_sup(s, j)
                body_html = _convert_latex_inner(body_raw, allow_stacked_frac=False, accent_color=accent_color)
                out.append(f'{rad_idx}√(<span style="text-decoration: overline;">{body_html}</span>)')
                i = j
                continue

            # Dấu mũ / trung bình / vectơ trên ký hiệu
            if cmd in ("bar", "overline"):
                while j < n and s[j] == " ":
                    j += 1
                grp, j = _extract_brace_group(s, j) if j < n and s[j] == "{" else _extract_subscript_or_sup(s, j)
                inner = _convert_latex_inner(grp, allow_stacked_frac=False, accent_color=accent_color)
                out.append(f'<span style="text-decoration: overline;">{inner}</span>')
                i = j
                continue
            if cmd in ("hat", "tilde", "vec"):
                while j < n and s[j] == " ":
                    j += 1
                grp, j = _extract_brace_group(s, j) if j < n and s[j] == "{" else _extract_subscript_or_sup(s, j)
                comb = "\u0302" if cmd == "hat" else ("\u0303" if cmd == "tilde" else "\u20d7")
                out.append(html.escape(grp) + comb)
                i = j
                continue

            if cmd in _LATEX_SYMBOLS:
                sym = _LATEX_SYMBOLS[cmd]
                # Thêm khoảng trống nhẹ cho các toán tử hai ngôi nếu cần
                if cmd in ("cdot", "times", "div", "pm", "mp", "approx", "simeq", "cong", "equiv", "propto", "neq", "ne", "leq", "le", "geq", "ge", "rightarrow", "to", "Rightarrow", "Leftrightarrow"):
                    out.append(f" {sym} ")
                else:
                    out.append(sym)
                i = j
                continue

            # Lệnh chưa có trong bảng: giữ tên chữ sạch thay vì in `\` thô
            out.append(html.escape(cmd))
            i = j
            continue

        if ch == "_":
            sub_raw, next_i = _extract_subscript_or_sup(s, i + 1)
            sub_html = _convert_latex_inner(sub_raw, allow_stacked_frac=False, accent_color=accent_color)
            out.append(f'<sub style="font-size: 78%;">{sub_html}</sub>')
            i = next_i
            continue

        if ch == "^":
            sup_raw, next_i = _extract_subscript_or_sup(s, i + 1)
            sup_clean = sup_raw.strip()
            if sup_clean in ("'", "\\prime"):
                out.append("′")
            else:
                sup_html = _convert_latex_inner(sup_raw, allow_stacked_frac=False, accent_color=accent_color)
                out.append(f'<sup style="font-size: 78%;">{sup_html}</sup>')
            i = next_i
            continue

        if ch == "{":
            grp, next_i = _extract_brace_group(s, i)
            out.append(_convert_latex_inner(grp, allow_stacked_frac=False, accent_color=accent_color))
            i = next_i
            continue

        if ch == "}":
            i += 1
            continue

        if ch == "'":
            out.append("′")
            i += 1
            continue

        out.append(html.escape(ch))
        i += 1

    rendered = "".join(out)
    rendered = re.sub(r" {2,}", " ", rendered)
    return rendered.strip()


def _prepare_mathtext_formula(expr: str) -> Optional[str]:
    """Chuẩn hóa LaTeX sang tập lệnh matplotlib.mathtext hỗ trợ; trả về None nếu có Unicode ngoài bảng."""
    s = _strip_sizing_wrappers(expr.strip())
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    # Chuyển \text{...} -> \mathrm{...} nếu chỉ chứa ASCII sạch
    def _repl_text(match: re.Match) -> str:
        inner = match.group(1)
        return f"\\mathrm{{{inner}}}" if all(ord(c) < 128 for c in inner) else inner

    s = re.sub(r"\\(?:text|textrm|mbox)\{([^{}]+)\}", _repl_text, s)
    if any(ord(c) > 127 for c in s):
        return None
    return s


def _render_display_png_tag(expr: str, fg_color: str, dpi: int = 160) -> Optional[str]:
    """Kết xuất biểu thức phức tạp (\\frac, \\sqrt, \\sum, \\int) sang thẻ <img> PNG trong suốt."""
    prep = _prepare_mathtext_formula(expr)
    if not prep:
        return None

    readable_alt = re.sub(r"<[^>]+>", "", _convert_latex_inner(expr, allow_stacked_frac=False))
    key = (prep, fg_color, dpi)
    cached = _MATH_PNG_CACHE.get(key)
    if cached is not None:
        _MATH_PNG_CACHE.move_to_end(key)
        b64_png, w_css, h_css = cached
        return (
            f'<img src="data:image/png;base64,{b64_png}" '
            f'width="{w_css}" height="{h_css}" '
            f'alt="{html.escape(readable_alt)}" style="vertical-align: middle;" />'
        )

    try:
        from matplotlib import mathtext
        from matplotlib.font_manager import FontProperties

        buf = io.BytesIO()
        prop = FontProperties(size=10.5)
        mathtext.math_to_image(f"${prep}$", buf, prop=prop, dpi=dpi, format="png", color=fg_color)
        raw_png = buf.getvalue()
        if len(raw_png) < 24 or raw_png[:8] != b"\x89PNG\r\n\x1a\n":
            return None
        w_px, h_px = struct.unpack(">II", raw_png[16:24])
        # Quy đổi kích thước pixel 160 DPI về kích thước logic CSS (~96 DPI) để giữ chữ sắc nét đúng tỷ lệ
        w_css = max(12, int(round(w_px * 96.0 / float(dpi))))
        h_css = max(12, int(round(h_px * 96.0 / float(dpi))))
        b64_png = base64.b64encode(raw_png).decode("ascii")

        _MATH_PNG_CACHE[key] = (b64_png, w_css, h_css)
        if len(_MATH_PNG_CACHE) > _MAX_PNG_CACHE:
            _MATH_PNG_CACHE.popitem(last=False)

        return (
            f'<img src="data:image/png;base64,{b64_png}" '
            f'width="{w_css}" height="{h_css}" '
            f'alt="{html.escape(readable_alt)}" style="vertical-align: middle;" />'
        )
    except Exception:
        return None


def latex_to_rich_html(
    expr: str,
    is_display: bool = False,
    fg_color: str = "#f1f5f9",
    accent_color: str = "#7dd3fc",
) -> str:
    """
    Chuyển đổi 1 biểu thức LaTeX sang HTML chuẩn phông Cambria Math / PNG HiDPI.
    Không bao giờ để sót dấu $, \\frac, \\cdot, \\text{...} thô.
    """
    clean_expr = (expr or "").strip()
    if is_display:
        if any(cmd in clean_expr for cmd in _COMPLEX_DISPLAY_COMMANDS):
            img_tag = _render_display_png_tag(clean_expr, fg_color=fg_color)
            if img_tag is not None:
                return f'<div class="math-display" align="center">{img_tag}</div>'
        body = _convert_latex_inner(clean_expr, allow_stacked_frac=True, accent_color=accent_color)
        return f'<div class="math-display" align="center">{body}</div>'

    body = _convert_latex_inner(clean_expr, allow_stacked_frac=False, accent_color=accent_color)
    return f'<span class="math-inline">{body}</span>'


def _looks_like_inline_math(inner: str) -> bool:
    """Phân biệt `$...$` toán học với giá tiền đơn giản (vd `$75` hoặc `$1,200/ngày`)."""
    s = inner.strip()
    if not s:
        return False
    # Giá tiền đơn giản không chứa biến số/toán tử LaTeX
    if re.fullmatch(r"[\d,.\s/]+(USD|đ|VND|bbl|Mscf|ngày|thùng)?", s, flags=re.IGNORECASE):
        return False
    return bool(re.search(r"[\\=^_{}<>+\-*/]|[A-Za-z]", s))


def _split_code_and_math(text: str) -> Tuple[str, Dict[str, Tuple[str, str]], Dict[str, Tuple[bool, str]]]:
    """
    Tách toàn bộ khối mã (```...```, `...`) và công thức ($$...$$, \\[...\\], \\(...\\), $...$)
    thành placeholder an toàn trước khi phân tích Markdown.
    """
    code_store: Dict[str, Tuple[str, str]] = {}
    math_store: Dict[str, Tuple[bool, str]] = {}

    # 1. Tách fenced code blocks ```lang ... ```
    def _repl_fenced(m: re.Match) -> str:
        tok = f"\x00CODEF_{len(code_store)}\x00"
        code_store[tok] = ("fenced", m.group(2))
        return tok

    work = re.sub(r"```([A-Za-z0-9_+-]*)\n?(.*?)```", _repl_fenced, text, flags=re.DOTALL)

    # 2. Tách inline code `...`
    def _repl_inline_code(m: re.Match) -> str:
        tok = f"\x00CODEI_{len(code_store)}\x00"
        code_store[tok] = ("inline", m.group(1))
        return tok

    work = re.sub(r"`([^`\n]+)`", _repl_inline_code, work)

    # 3. Tách display math $$...$$ và \[...\]
    def _repl_disp(m: re.Match) -> str:
        tok = f"\x00MATHD_{len(math_store)}\x00"
        math_store[tok] = (True, m.group(1))
        return tok

    work = re.sub(r"\$\$(.*?)\$\$", _repl_disp, work, flags=re.DOTALL)
    work = re.sub(r"\\\[(.*?)\\\]", _repl_disp, work, flags=re.DOTALL)

    # 4. Tách inline math \(...\)
    def _repl_paren_inline(m: re.Match) -> str:
        tok = f"\x00MATHI_{len(math_store)}\x00"
        math_store[tok] = (False, m.group(1))
        return tok

    work = re.sub(r"\\\((.*?)\\\)", _repl_paren_inline, work, flags=re.DOTALL)

    # 5. Quét thủ công $...$ trên từng dòng để tránh nhầm giá tiền `$75 ... $80` với toán học
    out_lines: List[str] = []
    for line in work.splitlines(keepends=True):
        res_chars: List[str] = []
        idx = 0
        ln_len = len(line)
        while idx < ln_len:
            ch = line[idx]
            if ch == "$" and (idx == 0 or line[idx - 1] != "\\"):
                # Không khớp nếu theo sau là khoảng trắng (vd "$ 50")
                if idx + 1 < ln_len and not line[idx + 1].isspace():
                    close_idx = idx + 1
                    found_close = -1
                    while close_idx < ln_len:
                        if line[close_idx] == "$" and line[close_idx - 1] != "\\":
                            cand = line[idx + 1:close_idx]
                            if cand and not cand[-1].isspace() and _looks_like_inline_math(cand):
                                found_close = close_idx
                                break
                        close_idx += 1
                    if found_close != -1:
                        tok = f"\x00MATHI_{len(math_store)}\x00"
                        math_store[tok] = (False, line[idx + 1:found_close])
                        res_chars.append(tok)
                        idx = found_close + 1
                        continue
            elif ch == "\\" and idx + 1 < ln_len and line[idx + 1] == "$":
                res_chars.append("$")
                idx += 2
                continue
            res_chars.append(ch)
            idx += 1
        out_lines.append("".join(res_chars))

    return "".join(out_lines), code_store, math_store


def _format_inline_markdown(text: str) -> str:
    """Chuyển đổi định dạng Markdown nội dòng (đậm/nghiêng) sau khi đã bảo vệ công thức & mã."""
    s = html.escape(text, quote=False)
    # Liên kết [label](url)
    s = re.sub(
        r"\[([^\]]+)\]\((https?://[^\s)]+)\)",
        r'<a href="\2" style="color: #38bdf8; text-decoration: none;">\1</a>',
        s,
    )
    # Đậm + nghiêng ***...***
    s = re.sub(r"\*\*\*(.+?)\*\*\*", r"<b><i>\1</i></b>", s)
    # Đậm **...** hoặc __...__
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<!\w)__(.+?)__(?!\w)", r"<b>\1</b>", s)
    # Nghiêng *...* hoặc _..._ (chỉ khớp ở ranh giới từ để không ăn vào tên biến Python snake_case)
    s = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"<i>\1</i>", s)
    s = re.sub(r"(?<![A-Za-z0-9_])_(?!\s)([^_\n]+?)(?<!\s)_(?![A-Za-z0-9_])", r"<i>\1</i>", s)
    return s


def _restore_placeholders(
    html_str: str,
    code_store: Dict[str, Tuple[str, str]],
    math_store: Dict[str, Tuple[bool, str]],
    fg_color: str,
    accent_color: str,
    code_bg: str,
    code_fg: str,
) -> str:
    """Phục hồi các placeholder công thức toán và mã nguồn thành HTML hoàn chỉnh."""
    res = html_str
    for tok, (is_disp, expr) in math_store.items():
        if tok in res:
            res = res.replace(tok, latex_to_rich_html(expr, is_display=is_disp, fg_color=fg_color, accent_color=accent_color))

    for tok, (kind, raw_code) in code_store.items():
        if tok in res:
            esc = html.escape(raw_code.strip("\n"))
            if kind == "fenced":
                repl = (
                    f'<pre style="background-color: {code_bg}; color: {code_fg}; '
                    f'padding: 8px 10px; border-radius: 6px; font-family: Consolas, \'Courier New\', monospace; '
                    f'font-size: 12px; margin: 6px 0; white-space: pre-wrap;">{esc}</pre>'
                )
            else:
                repl = (
                    f'<code style="background-color: {code_bg}; color: {code_fg}; '
                    f'padding: 1px 4px; border-radius: 4px; font-family: Consolas, \'Courier New\', monospace; '
                    f'font-size: 12px;">{esc}</code>'
                )
            res = res.replace(tok, repl)
    return res


def _is_table_separator(line: str) -> bool:
    stripped = line.strip()
    if "|" not in stripped:
        return False
    cells = [c.strip() for c in stripped.strip("|").split("|")]
    return bool(cells) and all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c)


def render_markdown_with_math(text: str, theme: str = "dark") -> str:
    """
    Kết xuất toàn bộ văn bản Markdown + công thức LaTeX sang HTML chuẩn cho `QTextBrowser.setHtml()`.
    """
    is_dark = str(theme).lower() != "light"
    fg_color = "#f1f5f9" if is_dark else "#0f172a"
    heading_color = "#6ee7b7" if is_dark else "#047857"
    accent_color = "#7dd3fc" if is_dark else "#0369a1"
    muted_border = "#334155" if is_dark else "#cbd5e1"
    math_bg = "#0f172a" if is_dark else "#f8fafc"
    code_bg = "#0b1220" if is_dark else "#f1f5f9"
    code_fg = "#e2e8f0" if is_dark else "#1e293b"
    table_head_bg = "#1e3a5f" if is_dark else "#e2e8f0"
    quote_bg = "#162235" if is_dark else "#f1f5f9"

    work, code_store, math_store = _split_code_and_math(text or "")
    lines = work.splitlines()
    blocks: List[str] = []
    i = 0
    n = len(lines)

    while i < n:
        ln = lines[i]
        stripped = ln.strip()

        if not stripped:
            i += 1
            continue

        # Đường kẻ ngang --- hoặc ===
        if re.fullmatch(r"[-*_]{3,}", stripped):
            blocks.append(f'<hr style="border: none; border-top: 1px solid {muted_border}; margin: 8px 0;" />')
            i += 1
            continue

        # Tiêu đề Markdown # .. ####
        m_head = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if m_head:
            lvl = len(m_head.group(1))
            sz_map = {1: 16, 2: 15, 3: 14, 4: 13.5, 5: 13, 6: 13}
            fsize = sz_map.get(lvl, 13)
            inner_h = _format_inline_markdown(m_head.group(2).strip())
            blocks.append(
                f'<div style="font-size: {fsize}px; font-weight: 700; color: {heading_color}; '
                f'margin: 8px 0 4px 0;">{inner_h}</div>'
            )
            i += 1
            continue

        # Bảng Markdown | a | b |
        if "|" in stripped and i + 1 < n and _is_table_separator(lines[i + 1]):
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2
            rows: List[List[str]] = []
            while i < n and "|" in lines[i].strip() and lines[i].strip():
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            th_html = "".join(
                f'<th style="background-color: {table_head_bg}; border: 1px solid {muted_border}; '
                f'padding: 5px 8px; text-align: left; font-weight: 700;">{_format_inline_markdown(h)}</th>'
                for h in headers
            )
            tr_html_list = []
            for row in rows:
                tds = "".join(
                    f'<td style="border: 1px solid {muted_border}; padding: 4px 8px;">{_format_inline_markdown(c)}</td>'
                    for c in row
                )
                tr_html_list.append(f"<tr>{tds}</tr>")
            blocks.append(
                f'<table cellspacing="0" cellpadding="0" style="border-collapse: collapse; width: 100%; '
                f'margin: 6px 0; font-size: 12.5px;">'
                f"<thead><tr>{th_html}</tr></thead><tbody>{''.join(tr_html_list)}</tbody></table>"
            )
            continue

        # Blockquote > ...
        if stripped.startswith(">"):
            q_lines = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(_format_inline_markdown(lines[i].strip().lstrip(">").strip()))
                i += 1
            blocks.append(
                f'<div style="border-left: 3px solid {accent_color}; background-color: {quote_bg}; '
                f'padding: 6px 10px; margin: 5px 0; border-radius: 0 6px 6px 0;">{"<br/>".join(q_lines)}</div>'
            )
            continue

        # Danh sách không đánh số (-, *)
        if re.match(r"^\s*[-*•]\s+", ln):
            items = []
            while i < n and re.match(r"^\s*[-*•]\s+", lines[i]):
                item_txt = re.sub(r"^\s*[-*•]\s+", "", lines[i]).strip()
                items.append(f'<li style="margin: 3px 0;">{_format_inline_markdown(item_txt)}</li>')
                i += 1
            blocks.append(f'<ul style="margin: 4px 0 6px 18px; padding-left: 0;">{"".join(items)}</ul>')
            continue

        # Danh sách đánh số (1., 2., ...)
        if re.match(r"^\s*\d+[.)]\s+", ln):
            items = []
            while i < n and re.match(r"^\s*\d+[.)]\s+", lines[i]):
                item_txt = re.sub(r"^\s*\d+[.)]\s+", "", lines[i]).strip()
                items.append(f'<li style="margin: 3px 0;">{_format_inline_markdown(item_txt)}</li>')
                i += 1
            blocks.append(f'<ol style="margin: 4px 0 6px 20px; padding-left: 0;">{"".join(items)}</ol>')
            continue

        # Khối display math hoặc fenced code đứng riêng trên dòng
        if re.fullmatch(r"\x00(?:MATHD|CODEF)_\d+\x00", stripped):
            blocks.append(stripped)
            i += 1
            continue

        # Đoạn văn bản thông thường
        para_lines = []
        while i < n:
            cur = lines[i].strip()
            if (
                not cur
                or re.match(r"^#{1,6}\s+", cur)
                or cur.startswith(">")
                or re.match(r"^\s*[-*•]\s+", lines[i])
                or re.match(r"^\s*\d+[.)]\s+", lines[i])
                or re.fullmatch(r"[-*_]{3,}", cur)
                or re.fullmatch(r"\x00(?:MATHD|CODEF)_\d+\x00", cur)
            ):
                break
            para_lines.append(_format_inline_markdown(cur))
            i += 1
        if para_lines:
            blocks.append(f'<p style="margin: 4px 0; line-height: 1.52;">{"<br/>".join(para_lines)}</p>')

    body_html = "\n".join(blocks)
    body_html = _restore_placeholders(
        body_html,
        code_store=code_store,
        math_store=math_store,
        fg_color=fg_color,
        accent_color=accent_color,
        code_bg=code_bg,
        code_fg=code_fg,
    )

    css = f"""
    <style type="text/css">
      body {{
        font-family: "Segoe UI", "Cambria Math", Arial, sans-serif;
        font-size: 13px;
        color: {fg_color};
        background: transparent;
        margin: 0;
        padding: 0;
      }}
      .math-inline {{
        font-family: "Cambria Math", "Segoe UI Symbol", "STIX Two Math", serif;
        font-size: 13.5px;
        color: {accent_color};
        font-style: normal;
      }}
      .math-display {{
        font-family: "Cambria Math", "Segoe UI Symbol", "STIX Two Math", serif;
        font-size: 14px;
        color: {fg_color};
        background-color: {math_bg};
        border: 1px solid {muted_border};
        border-radius: 6px;
        padding: 8px 10px;
        margin: 6px 0;
        text-align: center;
      }}
    </style>
    """
    return f"<!DOCTYPE html><html><head><meta charset=\"utf-8\"/>{css}</head><body>{body_html}</body></html>"


def format_streaming_preview(text: str) -> str:
    """
    Làm sạch nhanh ký hiệu LaTeX khi đang streaming từng token để người dùng không bị rối mắt
    trước khi `finalize_markdown()` dựng HTML/PNG đầy đủ.
    """
    s = (text or "").replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\(?:text|mathrm|textbf|mathbf)\{([^{}]+)\}", r"\1", s)
    for cmd, sym in (
        ("\\Delta", "Δ"),
        ("\\phi", "φ"),
        ("\\varphi", "φ"),
        ("\\mu", "μ"),
        ("\\omega", "ω"),
        ("\\lambda", "λ"),
        ("\\eta", "η"),
        ("\\sigma", "σ"),
        ("\\rho", "ρ"),
        ("\\pi", "π"),
        ("\\cdot", "·"),
        ("\\times", "×"),
        ("\\approx", "≈"),
        ("\\leq", "≤"),
        ("\\geq", "≥"),
        ("\\pm", "±"),
        ("\\rightarrow", "→"),
        ("\\to", "→"),
    ):
        s = s.replace(cmd, sym)
    return s
