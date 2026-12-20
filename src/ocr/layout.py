"""Lightweight layout analysis and reading-order reconstruction from OCR geometry."""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass

from src.ocr.tesseract_engine import OcrDocument, OcrLine, _build_line

_TABLE_DATE_CELL_RE = re.compile(
    r"^\s*(?:"
    r"(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+)?(?:19|20)\d{2}"
    r"(?:\s*[-–—to]+\s*(?:present|current|now|(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+)?(?:19|20)\d{2}))?"
    r"|\d{2}[/-]\d{2}[/-]\d{4}"
    r")\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class LayoutBlock:
    """Logical group of lines within a column or full-width banner."""

    block_index: int
    column_index: int
    bbox: tuple[int, int, int, int]
    lines: tuple[OcrLine, ...]
    text: str
    is_full_width: bool = False


@dataclass(frozen=True)
class LayoutDocument:
    """Reconstructed document reading order preserving original OcrLine geometry."""

    mode: str  # empty | single_column | multi_column
    column_count: int
    column_ranges: tuple[tuple[int, int], ...]
    blocks: tuple[LayoutBlock, ...]
    lines: tuple[OcrLine, ...]
    text: str


def split_wide_line_gaps(
    lines: list[OcrLine],
    *,
    image_width: int | None = None,
) -> list[OcrLine]:
    """Split lines where image-relative horizontal gaps indicate merged multi-column segments.

    Uses image/content-width ratios, median token height, and baseline intra-line word
    spacing rather than an arbitrary fixed pixel cutoff, while preserving narrow
    single-column layouts and key/value label lines.
    """
    if not lines:
        return []

    heights = [
        tok.height
        for ln in lines
        for tok in ln.tokens
        if tok.height > 0
    ]
    med_h = statistics.median(heights) if heights else 18.0

    valid_x = [(ln.bbox[0], ln.bbox[2]) for ln in lines if ln.bbox[2] > ln.bbox[0]]
    content_w = (max(x2 for _, x2 in valid_x) - min(x1 for x1, _ in valid_x)) if valid_x else 0
    ref_w = max(content_w, int(image_width)) if image_width and image_width > 0 else content_w
    if ref_w <= 0 or (ref_w / max(med_h, 1.0)) < 26.0:
        return list(lines)

    intra_gaps: list[float] = []
    for ln in lines:
        if len(ln.tokens) < 2:
            continue
        sorted_toks = tuple(sorted(ln.tokens, key=lambda t: (t.left, t.word_num)))
        for prev, tok in zip(sorted_toks, sorted_toks[1:]):
            g = tok.left - (prev.left + prev.width)
            if g > 0:
                intra_gaps.append(float(g))

    normal_gaps = [g for g in intra_gaps if g <= med_h * 2.5]
    if normal_gaps:
        word_gap_base = statistics.median(normal_gaps)
    else:
        word_gap_base = med_h * 0.45

    gap_threshold = max(ref_w * 0.14, med_h * 3.0, word_gap_base * 4.0)

    out: list[OcrLine] = []
    for ln in lines:
        if len(ln.tokens) < 2:
            out.append(ln)
            continue
        sorted_toks = tuple(sorted(ln.tokens, key=lambda t: (t.left, t.word_num)))
        groups: list[list] = [[sorted_toks[0]]]
        for tok in sorted_toks[1:]:
            prev = groups[-1][-1]
            gap = tok.left - (prev.left + prev.width)
            is_label_prefix = len(groups[-1]) <= 3 and prev.text.rstrip().endswith((":", "|"))
            if gap >= gap_threshold and not is_label_prefix:
                groups.append([tok])
            else:
                groups[-1].append(tok)
        if len(groups) == 1:
            out.append(ln)
        else:
            for grp in groups:
                out.append(_build_line(tuple(grp), ln.block_num, ln.par_num, ln.line_num))
    return out


def _find_columns(
    lines: list[OcrLine],
    min_x: int,
    max_x: int,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Detect X-column intervals separated by vertical whitespace gutters."""
    content_w = max_x - min_x
    if len(lines) < 4 or content_w < 120:
        return [(min_x, max_x)], []

    # Ignore wide full-width lines when detecting vertical gutters so banners don't hide columns.
    body_lines = [ln for ln in lines if (ln.bbox[2] - ln.bbox[0]) < 0.62 * content_w]
    if len(body_lines) < 4:
        return [(min_x, max_x)], []

    # X-occupancy difference array over [min_x, max_x]
    occ = [0] * (content_w + 2)
    for ln in body_lines:
        s = max(0, ln.bbox[0] - min_x)
        e = min(content_w, ln.bbox[2] - min_x)
        if e > s:
            occ[s] += 1
            occ[e] -= 1

    active = 0
    min_gutter = max(28, int(0.045 * content_w))
    gutters: list[tuple[int, int]] = []
    g_start: int | None = None
    for x in range(content_w + 1):
        active += occ[x]
        if active == 0:
            if g_start is None:
                g_start = min_x + x
        else:
            if g_start is not None:
                g_end = min_x + x
                if (g_end - g_start) >= min_gutter and g_start > min_x and g_end < max_x:
                    gutters.append((g_start, g_end))
                g_start = None

    if not gutters:
        return [(min_x, max_x)], []

    # Build column ranges between gutters.
    cols: list[tuple[int, int]] = []
    cur_start = min_x
    for gs, ge in gutters:
        cols.append((cur_start, gs))
        cur_start = ge
    cols.append((cur_start, max_x))

    # Validate that >= 2 columns have >= 2 body lines AND overlap vertically (side-by-side).
    col_buckets: dict[int, list[OcrLine]] = {i: [] for i in range(len(cols))}
    for ln in body_lines:
        col_buckets[_assign_column(ln, cols)].append(ln)

    active_cols = [i for i, b in col_buckets.items() if len(b) >= 2]
    if len(active_cols) < 2:
        return [(min_x, max_x)], []

    y_spans = [
        (min(ln.bbox[1] for ln in col_buckets[i]), max(ln.bbox[3] for ln in col_buckets[i]))
        for i in active_cols
    ]
    overlap_pairs = 0
    for i in range(len(y_spans)):
        for j in range(i + 1, len(y_spans)):
            y_ov = min(y_spans[i][1], y_spans[j][1]) - max(y_spans[i][0], y_spans[j][0])
            if y_ov > 0:
                overlap_pairs += 1
    if overlap_pairs == 0:
        return [(min_x, max_x)], []

    return cols, gutters


def _assign_column(line: OcrLine, columns: list[tuple[int, int]]) -> int:
    x1, _, x2, _ = line.bbox
    best_idx = 0
    best_overlap = -1
    for idx, (cx1, cx2) in enumerate(columns):
        ov = min(x2, cx2) - max(x1, cx1)
        if ov > best_overlap:
            best_overlap = ov
            best_idx = idx
    if best_overlap > 0:
        return best_idx
    mid = (x1 + x2) / 2.0
    return min(range(len(columns)), key=lambda i: abs(((columns[i][0] + columns[i][1]) / 2.0) - mid))


def _is_full_width_line(
    line: OcrLine,
    content_w: int,
    gutters: list[tuple[int, int]],
) -> bool:
    x1, _, x2, _ = line.bbox
    if (x2 - x1) >= 0.62 * content_w:
        return True
    # Also treat lines spanning directly across a detected column gutter as full-width headings.
    for gs, ge in gutters:
        if x1 < gs and x2 > ge:
            return True
    return False


def _group_lines_into_blocks(
    ordered_lines: list[OcrLine],
    column_index: int,
    start_block_idx: int,
    *,
    is_full_width: bool = False,
) -> list[LayoutBlock]:
    if not ordered_lines:
        return []
    line_heights = [max(1, ln.bbox[3] - ln.bbox[1]) for ln in ordered_lines]
    med_lh = statistics.median(line_heights) if line_heights else 20.0
    para_gap = max(16.0, med_lh * 1.55)

    grouped: list[list[OcrLine]] = [[ordered_lines[0]]]
    for ln in ordered_lines[1:]:
        prev = grouped[-1][-1]
        v_gap = ln.bbox[1] - prev.bbox[3]
        if (ln.block_num != prev.block_num and v_gap > med_lh * 0.4) or v_gap > para_gap:
            grouped.append([ln])
        else:
            grouped[-1].append(ln)

    blocks: list[LayoutBlock] = []
    for offset, grp in enumerate(grouped):
        bx1 = min(l.bbox[0] for l in grp)
        by1 = min(l.bbox[1] for l in grp)
        bx2 = max(l.bbox[2] for l in grp)
        by2 = max(l.bbox[3] for l in grp)
        blocks.append(
            LayoutBlock(
                block_index=start_block_idx + offset,
                column_index=column_index,
                bbox=(bx1, by1, bx2, by2),
                lines=tuple(grp),
                text="\n".join(l.text for l in grp),
                is_full_width=is_full_width,
            )
        )
    return blocks


def _merge_table_date_rows(lines: list[OcrLine]) -> list[OcrLine]:
    """Rejoin date/period left cells with same-row right descriptions in table layouts.

    Unlike two-column prose sidebars (where left cells contain headings/prose), table layouts
    repeat date/period tokens down a narrow left column aligned horizontally with descriptions.
    Merging only occurs when >=2 vertically-aligned left cells sharing a column band match
    dates/periods and represent >=60% of vertically paired rows in that band.
    """
    if len(lines) < 3:
        return lines

    heights = [max(1, ln.bbox[3] - ln.bbox[1]) for ln in lines]
    med_h = statistics.median(heights) if heights else 18.0
    row_y_tol = max(10.0, 0.65 * med_h)

    # Identify candidate horizontal pairs (left_idx, right_idx) on the same visual row.
    pair_by_left: dict[int, int] = {}
    used_right: set[int] = set()
    by_y = sorted(range(len(lines)), key=lambda i: ((lines[i].bbox[1] + lines[i].bbox[3]) / 2.0, lines[i].bbox[0]))
    for i in by_y:
        li = lines[i]
        cy_i = (li.bbox[1] + li.bbox[3]) / 2.0
        best_j: int | None = None
        best_dx = 10**9
        for j in by_y:
            if j == i or j in used_right:
                continue
            lj = lines[j]
            if lj.bbox[0] <= li.bbox[2]:
                continue
            cy_j = (lj.bbox[1] + lj.bbox[3]) / 2.0
            y_ov = min(li.bbox[3], lj.bbox[3]) - max(li.bbox[1], lj.bbox[1])
            if abs(cy_i - cy_j) <= row_y_tol and (y_ov > 0 or abs(cy_i - cy_j) <= 0.45 * med_h):
                dx = lj.bbox[0] - li.bbox[2]
                if dx < best_dx:
                    best_dx = dx
                    best_j = j
        if best_j is not None:
            pair_by_left[i] = best_j
            used_right.add(best_j)

    date_left_indices = [i for i in pair_by_left if _TABLE_DATE_CELL_RE.match(lines[i].text)]
    if len(date_left_indices) < 2:
        return lines

    # Restrict validation to paired left cells in the same left X band as the date cells.
    anchor_x = statistics.median([lines[i].bbox[0] for i in date_left_indices])
    band_left_indices = [i for i in pair_by_left if abs(lines[i].bbox[0] - anchor_x) <= 45]
    if not band_left_indices:
        return lines
    date_in_band = [i for i in band_left_indices if _TABLE_DATE_CELL_RE.match(lines[i].text)]
    if len(date_in_band) < 2 or (len(date_in_band) / len(band_left_indices)) < 0.6:
        return lines

    merge_set = set(date_in_band)
    consumed: set[int] = set()
    merged: list[OcrLine] = []
    for i in range(len(lines)):
        if i in consumed:
            continue
        if i in merge_set:
            j = pair_by_left[i]
            li, lj = lines[i], lines[j]
            consumed.add(i)
            consumed.add(j)
            if li.tokens and lj.tokens:
                combined_toks = tuple(sorted(li.tokens + lj.tokens, key=lambda t: (t.left, t.word_num)))
                merged.append(_build_line(combined_toks, li.block_num, li.par_num, li.line_num))
            else:
                x1 = min(li.bbox[0], lj.bbox[0])
                y1 = min(li.bbox[1], lj.bbox[1])
                x2 = max(li.bbox[2], lj.bbox[2])
                y2 = max(li.bbox[3], lj.bbox[3])
                mean_c = (li.mean_conf + lj.mean_conf) / 2.0
                merged.append(
                    OcrLine(
                        text=f"{li.text} {lj.text}".strip(),
                        mean_conf=round(mean_c, 2),
                        bbox=(x1, y1, x2, y2),
                        tokens=li.tokens + lj.tokens,
                        block_num=li.block_num,
                        par_num=li.par_num,
                        line_num=li.line_num,
                    )
                )
        elif i not in pair_by_left.values() or all(k not in merge_set or pair_by_left[k] != i for k in pair_by_left):
            merged.append(lines[i])
    return merged


def reconstruct_resume_layout(
    ocr_source: OcrDocument | list[OcrLine],
) -> LayoutDocument:
    """Reconstruct single-, two-, or N-column resume reading order from OCR geometry."""
    raw_lines = list(ocr_source.lines) if isinstance(ocr_source, OcrDocument) else list(ocr_source)
    if not raw_lines:
        return LayoutDocument(
            mode="empty",
            column_count=0,
            column_ranges=(),
            blocks=(),
            lines=(),
            text="",
        )

    img_w = ocr_source.image_width if isinstance(ocr_source, OcrDocument) else None
    lines = split_wide_line_gaps(raw_lines, image_width=img_w)
    lines = _merge_table_date_rows(lines)
    lines.sort(key=lambda ln: (ln.bbox[1], ln.bbox[0]))

    min_x = min(ln.bbox[0] for ln in lines)
    max_x = max(ln.bbox[2] for ln in lines)
    content_w = max(1, max_x - min_x)

    columns, gutters = _find_columns(lines, min_x=min_x, max_x=max_x)
    if len(columns) <= 1:
        blocks = _group_lines_into_blocks(lines, column_index=0, start_block_idx=0)
        return LayoutDocument(
            mode="single_column",
            column_count=1,
            column_ranges=((min_x, max_x),),
            blocks=tuple(blocks),
            lines=tuple(lines),
            text="\n".join(ln.text for ln in lines),
        )

    # Partition multi-column regions around full-width headings/banners.
    full_width_flags = [_is_full_width_line(ln, content_w, gutters) for ln in lines]
    regions: list[tuple[bool, list[OcrLine]]] = []
    for ln, is_fw in zip(lines, full_width_flags):
        if is_fw:
            regions.append((True, [ln]))
        else:
            if regions and not regions[-1][0]:
                regions[-1][1].append(ln)
            else:
                regions.append((False, [ln]))

    ordered_lines: list[OcrLine] = []
    all_blocks: list[LayoutBlock] = []
    block_cursor = 0

    for is_fw, reg_lines in regions:
        if is_fw:
            for fw_ln in reg_lines:
                ordered_lines.append(fw_ln)
                all_blocks.append(
                    LayoutBlock(
                        block_index=block_cursor,
                        column_index=-1,
                        bbox=fw_ln.bbox,
                        lines=(fw_ln,),
                        text=fw_ln.text,
                        is_full_width=True,
                    )
                )
                block_cursor += 1
            continue

        # Multi-column region: read column-by-column left-to-right, top-to-bottom within each column.
        by_col: dict[int, list[OcrLine]] = {i: [] for i in range(len(columns))}
        for ln in reg_lines:
            by_col[_assign_column(ln, columns)].append(ln)

        for col_idx in range(len(columns)):
            col_lines = sorted(by_col[col_idx], key=lambda l: (l.bbox[1], l.bbox[0]))
            if not col_lines:
                continue
            ordered_lines.extend(col_lines)
            col_blocks = _group_lines_into_blocks(
                col_lines, column_index=col_idx, start_block_idx=block_cursor
            )
            all_blocks.extend(col_blocks)
            block_cursor += len(col_blocks)

    return LayoutDocument(
        mode="multi_column",
        column_count=len(columns),
        column_ranges=tuple(columns),
        blocks=tuple(all_blocks),
        lines=tuple(ordered_lines),
        text="\n".join(ln.text for ln in ordered_lines),
    )
