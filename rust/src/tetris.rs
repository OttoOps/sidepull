//! Deterministic Tetris engine, ADR 0010 information boundary, and Sidepull player.
//!
//! Faithful pure-Rust port of `scripts/unridden/play_tetris.py`:
//! - Default crate (zero `axum`/`hyper`/`clap` dependencies): board/piece/rotation/
//!   scoring/feature extraction, Pareto pruning, two-move lookahead planning, NES
//!   real-time gravity/DAS/tapping physics, strict ADR 0010 one-preview information
//!   boundary (`one-preview-confirmed-board-v1`), prompt construction, knockout /
//!   score / strategy / heuristic / rules / random agents, and exact JSONL replay
//!   trace output consumed by `scripts/sidepull/tetris_replay.html`.
//! - `#[cfg(feature = "server")]`: HTTP player (`SidepullTetrisClient`) targeting the
//!   gateway (`:8092` default), native `/v2` snapshots (`:8091`), or ordinary `/v1`
//!   (`:8090`), reusing `crate::validate::HttpClient`.

use crate::bench::{PythonRandom, round_ties_even_digits};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    fmt,
    fs::{self, File},
    future::Future,
    io::{self, Write},
    path::PathBuf,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

#[cfg(feature = "server")]
use crate::validate::{HttpClient, ValidateError};
#[cfg(feature = "server")]
use std::time::Duration;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

pub const WIDTH: usize = 10;
pub const HEIGHT: usize = 20;
pub const WELL: usize = WIDTH - 1;
pub const DANGER_HEIGHT: usize = 12;
pub const INFORMATION_RULES: &str = "one-preview-confirmed-board-v1";

pub const NES_POINTS: [usize; 5] = [0, 40, 100, 300, 1200];

pub const FPS: f64 = 60.0988;
pub const GRAVITY: [usize; 29] = [
    48, 43, 38, 33, 28, 23, 18, 13, 8, 6, 5, 5, 5, 4, 4, 4, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
];
pub const DAS_DELAY: usize = 16;
pub const DAS_REPEAT: usize = 6;
pub const LINE_CLEAR_FRAMES: usize = 18;

pub const RULES: &str = "You are playing Tetris on a 10-wide, 20-tall well. '#' is a filled cell, '.' is empty. Pieces drop straight down. Full rows clear. The game ends when the stack reaches the top. Good play keeps the stack low and flat, avoids covered holes, and clears lines.";

pub const STRATEGY: &str = "GOAL: finish with the highest possible score, not just survive.\n\n\
SCORING (NES): single 40, double 100, triple 300, Tetris (4 lines at once) 1200,\n\
each multiplied by (level + 1). The level rises every 10 lines. One Tetris is\n\
worth 30 singles, so a clear of fewer than 4 lines wastes rows that could have\n\
become part of a Tetris.\n\n\
STRATEGY used by high-scoring players:\n\
1. Keep column 9 (the rightmost) empty as the well. Only an I piece goes in the\n   \
well, and only when it clears a Tetris.\n\
2. Stack columns 0-8 flat with no holes: keep the spread between their highest\n   \
and lowest column at 2 or less and never cover an empty cell.\n\
3. Build up to 4 or more Tetris-ready rows, then drop an I into the well.\n\
4. Burn (take a single, double or triple) only when the stack is dangerously\n   \
high (above 12 of 20 rows), when the well is blocked and must be dug out,\n   \
or when the clear removes holes. Survival beats score.\n\
5. Use the next piece: if it is an I and rows are Tetris-ready, keep the well\n   \
open for it. After a long wait for an I, keep the stack low.";

pub const SCORE_LEVELS: [&str; 5] = ["terrible", "bad", "mediocre", "good", "excellent"];

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Error returned by Tetris game rules, ADR 0010 boundary checks, or decision clients.
#[derive(Debug)]
pub enum TetrisError {
    /// Configuration, invalid options, or ADR 0010 information-boundary violation (exit 2).
    Invalid(String),
    /// Compiled decision request exceeded model context budget (HTTP 422 `budget_error`).
    Budget(String),
    /// Transport, protocol, or server error (exit 1).
    Client(String),
    /// Filesystem I/O error writing trace output (exit 2).
    Io(io::Error),
}

impl TetrisError {
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }

    pub fn budget(message: impl Into<String>) -> Self {
        Self::Budget(message.into())
    }

    pub fn client(message: impl Into<String>) -> Self {
        Self::Client(message.into())
    }

    pub fn exit_code(&self) -> u8 {
        match self {
            Self::Invalid(_) | Self::Io(_) => 2,
            Self::Budget(_) | Self::Client(_) => 1,
        }
    }
}

impl fmt::Display for TetrisError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(msg) | Self::Budget(msg) | Self::Client(msg) => f.write_str(msg),
            Self::Io(err) => fmt::Display::fmt(err, f),
        }
    }
}

impl std::error::Error for TetrisError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for TetrisError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

#[cfg(feature = "server")]
impl From<ValidateError> for TetrisError {
    fn from(err: ValidateError) -> Self {
        match err {
            ValidateError::Config(msg) => Self::Invalid(msg),
            ValidateError::CheckFailed(msg) => Self::Client(msg),
        }
    }
}

pub type Result<T> = std::result::Result<T, TetrisError>;

// ---------------------------------------------------------------------------
// Core geometry, board, scoring, and features
// ---------------------------------------------------------------------------

/// The seven standard tetrominoes in `play_tetris.py::SHAPES` order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Piece {
    I,
    O,
    T,
    S,
    Z,
    J,
    L,
}

impl Piece {
    pub const ALL: [Piece; 7] = [
        Piece::I,
        Piece::O,
        Piece::T,
        Piece::S,
        Piece::Z,
        Piece::J,
        Piece::L,
    ];

    pub const fn as_char(self) -> char {
        match self {
            Self::I => 'I',
            Self::O => 'O',
            Self::T => 'T',
            Self::S => 'S',
            Self::Z => 'Z',
            Self::J => 'J',
            Self::L => 'L',
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::I => "I",
            Self::O => "O",
            Self::T => "T",
            Self::S => "S",
            Self::Z => "Z",
            Self::J => "J",
            Self::L => "L",
        }
    }

    pub const fn from_char(ch: char) -> Option<Self> {
        match ch {
            'I' => Some(Self::I),
            'O' => Some(Self::O),
            'T' => Some(Self::T),
            'S' => Some(Self::S),
            'Z' => Some(Self::Z),
            'J' => Some(Self::J),
            'L' => Some(Self::L),
            _ => None,
        }
    }

    const fn base_shape(self) -> [(i32, i32); 4] {
        match self {
            Self::I => [(0, 0), (0, 1), (0, 2), (0, 3)],
            Self::O => [(0, 0), (0, 1), (1, 0), (1, 1)],
            Self::T => [(0, 1), (1, 0), (1, 1), (1, 2)],
            Self::S => [(0, 1), (0, 2), (1, 0), (1, 1)],
            Self::Z => [(0, 0), (0, 1), (1, 1), (1, 2)],
            Self::J => [(0, 0), (1, 0), (1, 1), (1, 2)],
            Self::L => [(0, 2), (1, 0), (1, 1), (1, 2)],
        }
    }
}

impl fmt::Display for Piece {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Four sorted `(row, col)` cell coordinates.
pub type Cells = [(usize, usize); 4];

/// 20x10 Tetris well; `'.'` is empty and piece letters (`'I'`, `'O'`, ...) are filled.
/// Row `0` is the top.
pub type Board = [[char; WIDTH]; HEIGHT];

/// Normalize four signed cell coordinates to origin `(0, 0)` sorted lexicographically.
pub fn normalize(cells: [(i32, i32); 4]) -> Cells {
    let r0 = cells.iter().map(|&(r, _)| r).min().unwrap_or(0);
    let c0 = cells.iter().map(|&(_, c)| c).min().unwrap_or(0);
    let mut out = [(0usize, 0usize); 4];
    for (idx, &(r, c)) in cells.iter().enumerate() {
        out[idx] = ((r - r0) as usize, (c - c0) as usize);
    }
    out.sort_unstable();
    out
}

/// Derive distinct clockwise 90-degree rotations for a tetromino, preserving rotation 0 first.
pub fn rotations(piece: Piece) -> Vec<Cells> {
    let mut out = Vec::with_capacity(4);
    let mut cells = piece.base_shape();
    for _ in 0..4 {
        let norm = normalize(cells);
        if !out.contains(&norm) {
            out.push(norm);
        }
        for cell in &mut cells {
            *cell = (cell.1, -cell.0);
        }
    }
    out
}

/// Create an empty 20x10 board filled with `'.'`.
pub const fn empty_board() -> Board {
    [['.'; WIDTH]; HEIGHT]
}

/// Convert a board to 20 strings of length 10 matching JSONL trace format.
pub fn board_to_strings(board: &Board) -> Vec<String> {
    board
        .iter()
        .map(|row| row.iter().collect::<String>())
        .collect()
}

/// Return whether `cells` placed at `(top, left)` stays inside bounds and on empty cells.
pub fn fits(board: &Board, cells: &Cells, top: isize, left: isize) -> bool {
    for &(r, c) in cells {
        let rr = top + r as isize;
        let cc = left + c as isize;
        if rr < 0 || rr >= HEIGHT as isize || cc < 0 || cc >= WIDTH as isize {
            return false;
        }
        if board[rr as usize][cc as usize] != '.' {
            return false;
        }
    }
    true
}

/// NES line-clear points: base `{0, 40, 100, 300, 1200} * (level + 1)`.
pub fn nes_points(lines: usize, level: usize) -> usize {
    NES_POINTS.get(lines).copied().unwrap_or(0) * (level + 1)
}

fn clear_name(lines: usize) -> &'static str {
    match lines {
        1 => "single",
        2 => "double",
        3 => "triple",
        4 => "TETRIS",
        _ => "",
    }
}

/// Deterministic post-placement board features matching `play_tetris.py::Features`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Features {
    pub lines: usize,
    pub holes: usize,
    pub new_holes: usize,
    pub agg_height: usize,
    pub max_height: usize,
    pub bumpiness: usize,
    pub well_height: usize,
    pub well_height_before: usize,
    pub ready_rows: usize,
    pub ready_rows_before: usize,
    pub spread: usize,
}

/// One legal hard-drop placement (or two-move plan) with resulting board and features.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    pub key: String,
    pub piece: Piece,
    pub rotation: isize,
    pub left: usize,
    pub cells: Cells,
    pub board: Board,
    pub features: Features,
}

/// Height of each column (`0..=HEIGHT`).
pub fn column_heights(board: &Board) -> [usize; WIDTH] {
    let mut heights = [0usize; WIDTH];
    for (c, height) in heights.iter_mut().enumerate() {
        for (r, row) in board.iter().enumerate() {
            if row[c] != '.' {
                *height = HEIGHT - r;
                break;
            }
        }
    }
    heights
}

/// Count covered empty cells beneath at least one filled cell in their column.
pub fn count_holes(board: &Board) -> usize {
    let mut holes = 0usize;
    for c in 0..WIDTH {
        let mut seen = false;
        for row in board {
            if row[c] != '.' {
                seen = true;
            } else if seen {
                holes += 1;
            }
        }
    }
    holes
}

/// Rows above the well column's top that have columns `0..WELL` completely filled.
pub fn ready_rows(board: &Board) -> usize {
    let top = HEIGHT - column_heights(board)[WELL];
    (0..top)
        .filter(|&r| (0..WELL).all(|c| board[r][c] != '.'))
        .count()
}

/// Compute all [`Features`] comparing `before` and `after` given `lines` cleared.
pub fn features_of(before: &Board, after: &Board, lines: usize) -> Features {
    let heights = column_heights(after);
    let holes = count_holes(after);
    let before_holes = count_holes(before);
    let stack = &heights[..WELL];
    let max_stack = stack.iter().copied().max().unwrap_or(0);
    let min_stack = stack.iter().copied().min().unwrap_or(0);
    let bumpiness: usize = heights
        .windows(2)
        .map(|pair| pair[0].abs_diff(pair[1]))
        .sum();
    Features {
        lines,
        holes,
        new_holes: holes.saturating_sub(before_holes),
        agg_height: heights.iter().sum(),
        max_height: heights.iter().copied().max().unwrap_or(0),
        bumpiness,
        well_height: heights[WELL],
        well_height_before: column_heights(before)[WELL],
        ready_rows: ready_rows(after),
        ready_rows_before: ready_rows(before),
        spread: max_stack - min_stack,
    }
}

/// Place already-positioned `cells` onto `board` and clear completed rows.
pub fn drop_piece(board: &Board, piece: Piece, cells: &Cells) -> (Board, usize) {
    let mut next = *board;
    let ch = piece.as_char();
    for &(r, c) in cells {
        next[r][c] = ch;
    }
    let mut kept = Vec::with_capacity(HEIGHT);
    for row in next {
        if row.contains(&'.') {
            kept.push(row);
        }
    }
    let lines = HEIGHT - kept.len();
    let mut out = empty_board();
    for (dst, row) in out[lines..].iter_mut().zip(kept) {
        *dst = row;
    }
    (out, lines)
}

/// Place a placement's cells onto `board` without clearing full rows (for `score` visuals).
pub fn drop_only(board: &Board, placement: &Placement) -> Board {
    let mut next = *board;
    let ch = placement.piece.as_char();
    for &(r, c) in &placement.cells {
        next[r][c] = ch;
    }
    next
}

/// Render the board from the highest filled row down, eliding empty sky rows.
pub fn render_board(board: &Board, highlight: &[(usize, usize)], dense: bool) -> String {
    let marks: HashSet<(usize, usize)> = highlight.iter().copied().collect();
    let first = (0..HEIGHT)
        .find(|&r| board[r].iter().any(|&ch| ch != '.'))
        .unwrap_or(HEIGHT);
    let mut lines = Vec::new();
    if first > 0 {
        lines.push(format!("({first} empty rows above)"));
    }
    for (r, board_row) in board.iter().enumerate().skip(first) {
        let mut row = String::with_capacity(WIDTH);
        for (c, &cell) in board_row.iter().enumerate() {
            if marks.contains(&(r, c)) {
                row.push('@');
            } else if cell != '.' {
                row.push('#');
            } else {
                row.push('.');
            }
        }
        if dense {
            lines.push(format!("|{row}|"));
        } else {
            let spaced = row
                .chars()
                .map(|ch| ch.to_string())
                .collect::<Vec<_>>()
                .join(" ");
            lines.push(format!("|{spaced}|"));
        }
    }
    if dense {
        lines.push(format!("+{}+", "-".repeat(WIDTH)));
        let cols: String = (0..WIDTH).map(|c| char::from(b'0' + c as u8)).collect();
        lines.push(format!(" {cols}"));
    } else {
        lines.push(format!("+{}+", "-".repeat(2 * WIDTH - 1)));
        let cols = (0..WIDTH)
            .map(|c| c.to_string())
            .collect::<Vec<_>>()
            .join(" ");
        lines.push(format!(" {cols}"));
    }
    lines.join("\n")
}

/// Enumerate every distinct legal hard-drop placement of `piece` on `board`.
pub fn placements(board: &Board, piece: Piece) -> Vec<Placement> {
    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for (rot, cells) in rotations(piece).into_iter().enumerate() {
        let width = cells.iter().map(|&(_, c)| c).max().unwrap_or(0) + 1;
        for left in 0..=(WIDTH - width) {
            if !fits(board, &cells, 0, left as isize) {
                continue;
            }
            let mut top = 0usize;
            while fits(board, &cells, (top + 1) as isize, left as isize) {
                top += 1;
            }
            let mut placed = [(0usize, 0usize); 4];
            for (idx, &(r, c)) in cells.iter().enumerate() {
                placed[idx] = (top + r, left + c);
            }
            let (after, lines) = drop_piece(board, piece, &placed);
            let fingerprint = render_board(&after, &[], false);
            if !seen.insert(fingerprint) {
                continue;
            }
            out.push(Placement {
                key: format!("r{rot}c{left}"),
                piece,
                rotation: rot as isize,
                left,
                cells: placed,
                board: after,
                features: features_of(board, &after, lines),
            });
        }
    }
    out
}

/// Return true if `a` is at least as good as `b` on `(-lines, holes, agg_height, bumpiness)`
/// and strictly better on at least one measure.
pub fn dominates(a: &Features, b: &Features) -> bool {
    let va = (
        -(a.lines as isize),
        a.holes as isize,
        a.agg_height as isize,
        a.bumpiness as isize,
    );
    let vb = (
        -(b.lines as isize),
        b.holes as isize,
        b.agg_height as isize,
        b.bumpiness as isize,
    );
    va != vb && va.0 <= vb.0 && va.1 <= vb.1 && va.2 <= vb.2 && va.3 <= vb.3
}

/// Drop placements dominated on all four core measures by another candidate.
pub fn prune(cands: &[Placement]) -> Vec<Placement> {
    cands
        .iter()
        .filter(|p| !cands.iter().any(|q| dominates(&q.features, &p.features)))
        .cloned()
        .collect()
}

/// Two-move plan pair `(first_move, second_move)`.
pub type Plan = (Placement, Placement);

/// Enumerate every legal two-move plan for `piece` followed by visible `upcoming`.
pub fn two_move_plans(
    board: &Board,
    piece: Piece,
    upcoming: Piece,
) -> (Vec<Placement>, HashMap<String, Plan>) {
    let base_holes = count_holes(board);
    let mut out = Vec::new();
    let mut parts = HashMap::new();
    for first in placements(board, piece) {
        for second in placements(&first.board, upcoming) {
            let f1 = first.features;
            let f2 = second.features;
            let key = format!("{}+{}", first.key, second.key);
            out.push(Placement {
                key: key.clone(),
                piece,
                rotation: first.rotation,
                left: first.left,
                cells: first.cells,
                board: second.board,
                features: Features {
                    lines: f1.lines + f2.lines,
                    holes: f2.holes,
                    new_holes: f2.holes.saturating_sub(base_holes),
                    agg_height: f2.agg_height,
                    max_height: f2.max_height,
                    bumpiness: f2.bumpiness,
                    well_height: f2.well_height,
                    well_height_before: f1.well_height_before,
                    ready_rows: f2.ready_rows,
                    ready_rows_before: f1.ready_rows_before,
                    spread: f2.spread,
                },
            });
            parts.insert(key, (first.clone(), second));
        }
    }
    (out, parts)
}

fn sorted_cols(p: &Placement) -> Vec<usize> {
    let set: BTreeSet<usize> = p.cells.iter().map(|&(_, c)| c).collect();
    set.into_iter().collect()
}

pub fn span_of(p: &Placement) -> String {
    let cols = sorted_cols(p);
    if cols.len() == 1 {
        format!("col {}", cols[0])
    } else {
        format!("cols {}-{}", cols[0], cols[cols.len() - 1])
    }
}

pub fn describe_plan(plan: &Placement, parts: &HashMap<String, Plan>) -> String {
    let (first, second) = &parts[&plan.key];
    let f = plan.features;
    format!(
        "now {}, then {} {}: clears {}, {} new holes, height {}, bumpiness {}",
        span_of(first),
        second.piece,
        span_of(second),
        f.lines,
        f.new_holes,
        f.max_height,
        f.bumpiness
    )
}

pub fn describe_compact(p: &Placement) -> String {
    let f = p.features;
    format!(
        "{}: clears {}, {} new holes, height {}, bumpiness {}",
        span_of(p),
        f.lines,
        f.new_holes,
        f.max_height,
        f.bumpiness
    )
}

pub fn describe(p: &Placement) -> String {
    let f = p.features;
    let cols = sorted_cols(p);
    let span = if cols.len() == 1 {
        format!("column {}", cols[0])
    } else {
        format!("columns {}-{}", cols[0], cols[cols.len() - 1])
    };
    format!(
        "rotation {}, {span}: clears {} line(s), creates {} new hole(s), stack height {}, bumpiness {}",
        p.rotation, f.lines, f.new_holes, f.max_height, f.bumpiness
    )
}

/// Controller-visible state at decision start (ADR 0010); unseen preview is `None`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Status {
    pub score: usize,
    pub level: usize,
    pub lines: usize,
    pub next_piece: Option<Piece>,
    pub since_i: usize,
}

pub fn describe_strategic(p: &Placement, status: Status) -> String {
    let f = p.features;
    let cols = sorted_cols(p);
    let span = if cols.len() == 1 {
        format!("column {}", cols[0])
    } else {
        format!("columns {}-{}", cols[0], cols[cols.len() - 1])
    };
    let mut clear = if f.lines > 0 {
        format!(
            "{} (+{} points)",
            clear_name(f.lines),
            nes_points(f.lines, status.level)
        )
    } else {
        "no clear".to_owned()
    };
    if f.lines > 0 && f.lines < 4 && f.ready_rows_before > f.ready_rows {
        let burned = f.ready_rows_before - f.ready_rows;
        clear.push_str(&format!(", burns {burned} Tetris-ready rows"));
    }
    let well = if f.well_height == 0 {
        "well open".to_owned()
    } else if f.well_height_before == 0 {
        "BLOCKS the well".to_owned()
    } else {
        format!("well still blocked ({} high)", f.well_height)
    };
    format!(
        "{span}: {clear}; {} new hole(s); {well}; {} Tetris-ready row(s); spread {}; stack height {}",
        f.new_holes, f.ready_rows, f.spread, f.max_height
    )
}

/// Apply the high-score strategy's hard rules, skipping any rule that would empty the pool.
pub fn strategy_filter(board: &Board, cands: &[Placement]) -> Vec<Placement> {
    fn keep(rule: impl Fn(&Placement) -> bool, pool: Vec<Placement>) -> Vec<Placement> {
        let filtered: Vec<Placement> = pool.iter().filter(|p| rule(p)).cloned().collect();
        if filtered.is_empty() { pool } else { filtered }
    }

    if cands.is_empty() {
        return Vec::new();
    }
    if column_heights(board).into_iter().max().unwrap_or(0) > DANGER_HEIGHT {
        let lowest = cands.iter().map(|p| p.features.max_height).min().unwrap();
        let kept: Vec<Placement> = cands
            .iter()
            .filter(|p| p.features.max_height == lowest)
            .cloned()
            .collect();
        let fewest = kept.iter().map(|p| p.features.new_holes).min().unwrap();
        return kept
            .into_iter()
            .filter(|p| p.features.new_holes == fewest)
            .collect();
    }
    let fewest = cands.iter().map(|p| p.features.new_holes).min().unwrap();
    let kept: Vec<Placement> = cands
        .iter()
        .filter(|p| p.features.new_holes == fewest)
        .cloned()
        .collect();
    let kept = keep(
        |p| !(p.features.well_height_before == 0 && p.features.well_height > 0),
        kept,
    );
    keep(
        |p| p.features.lines == 4 || !p.cells.iter().any(|&(_, c)| c == WELL),
        kept,
    )
}

/// Yiyuan Lee fixed linear heuristic evaluator.
pub fn heuristic_value(p: &Placement) -> f64 {
    let f = p.features;
    -0.510066 * f.agg_height as f64 + 0.760666 * f.lines as f64
        - 0.35663 * f.holes as f64
        - 0.184483 * f.bumpiness as f64
}

/// First candidate achieving the maximum score (matches Python `max(cands, key=...)`).
fn best_candidate_by<F>(cands: &[Placement], mut key: F) -> Placement
where
    F: FnMut(&Placement) -> f64,
{
    let mut best = &cands[0];
    let mut best_score = key(best);
    for cand in &cands[1..] {
        let score = key(cand);
        if score > best_score {
            best = cand;
            best_score = score;
        }
    }
    best.clone()
}

// ---------------------------------------------------------------------------
// Real-time NES gravity, DAS, and tapping physics
// ---------------------------------------------------------------------------

/// Real-time lateral movement model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MovementMode {
    Das,
    Charged,
    Tap,
}

impl MovementMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Das => "das",
            Self::Charged => "charged",
            Self::Tap => "tap",
        }
    }
}

impl fmt::Display for MovementMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// NES entry delay (ARE) in frames based on previous lock height.
pub const fn entry_delay(lock_height: usize) -> usize {
    10 + 2 * ((lock_height + 1) / 4)
}

/// NES gravity in frames per row at `level`.
pub const fn frames_per_row(level: usize) -> usize {
    if level < GRAVITY.len() {
        GRAVITY[level]
    } else {
        1
    }
}

/// Spawn column for a newly generated piece.
pub const fn spawn_left(piece: Piece) -> usize {
    if matches!(piece, Piece::O) { 4 } else { 3 }
}

/// Return whether `piece` can spawn at row 0 in rotation 0.
pub fn spawn_fits(board: &Board, piece: Piece) -> bool {
    let shape = rotations(piece)[0];
    fits(board, &shape, 0, spawn_left(piece) as isize)
}

/// Frame offsets from input start when each horizontal column shift lands.
pub fn shift_frames(
    shifts: usize,
    movement: MovementMode,
    tap_hz: f64,
    charge: usize,
) -> Vec<usize> {
    match movement {
        MovementMode::Tap => {
            let gap = ((FPS / tap_hz).round_ties_even() as usize).max(2);
            (0..shifts).map(|k| gap * k).collect()
        }
        MovementMode::Charged if charge > 0 => {
            let first = DAS_DELAY.saturating_sub(charge);
            (0..shifts).map(|k| first + DAS_REPEAT * k).collect()
        }
        MovementMode::Das | MovementMode::Charged => (0..shifts)
            .map(|k| {
                if k == 0 {
                    0
                } else {
                    DAS_DELAY + DAS_REPEAT * (k - 1)
                }
            })
            .collect(),
    }
}

/// Real-time landing outcome metadata matching `play_tetris.py::realtime_landing`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RealtimeLandingInfo {
    pub latency_ms: f64,
    pub frames_per_row: usize,
    pub rows_fallen_at_decision: usize,
    pub outcome: String,
    pub lock_frame: usize,
    pub movement: String,
    pub charge_frames: usize,
    pub lock_height: usize,
}

/// Simulate NES gravity and movement when a decision arrives after `latency_s`.
///
/// Returns `(landed_placement, matched_target, info)`.
pub fn realtime_landing(
    board: &Board,
    target: &Placement,
    latency_s: f64,
    level: usize,
    movement: MovementMode,
    tap_hz: f64,
    charge: usize,
) -> (Placement, bool, RealtimeLandingInfo) {
    let fpr = frames_per_row(level);
    let piece = target.piece;
    let piece_rotations = rotations(piece);
    let mut shape = piece_rotations[0];
    let mut top = 0isize;
    let mut left = spawn_left(piece) as isize;
    let start = (latency_s * FPS).ceil() as usize;
    let target_left = target.left as isize;
    let step: isize = if target_left > left { 1 } else { -1 };
    let shifts = target_left.unsigned_abs().abs_diff(left.unsigned_abs());
    let held = if start == 0 { charge } else { 0 };
    let schedule = shift_frames(shifts, movement, tap_hz, held);
    let shift_at: HashSet<usize> = schedule.iter().map(|&f| start + f).collect();
    let done_at = shift_at.iter().copied().max().unwrap_or(start);

    let mut outcome = "on time";
    let mut fallen = 0usize;
    let mut planning = true;
    let mut frame = 0usize;

    loop {
        if frame == start {
            fallen = top as usize;
            if target.rotation > 0 {
                let rotated = piece_rotations[target.rotation as usize];
                if fits(board, &rotated, top, left) {
                    shape = rotated;
                } else {
                    planning = false;
                    outcome = "rotation blocked";
                }
            }
        }
        if planning && frame >= start && shift_at.contains(&frame) {
            if fits(board, &shape, top, left + step) {
                left += step;
            } else {
                planning = false;
                outcome = "shift blocked";
            }
        }
        if planning && frame >= done_at {
            while fits(board, &shape, top + 1, left) {
                top += 1;
            }
            break;
        }
        if frame > 0 && frame.is_multiple_of(fpr) {
            if fits(board, &shape, top + 1, left) {
                top += 1;
            } else {
                if planning {
                    if frame < start {
                        outcome = "landed before the decision";
                        fallen = top as usize;
                    } else {
                        outcome = "landed before reaching the target";
                    }
                }
                break;
            }
        }
        frame += 1;
    }

    let mut cells = [(0usize, 0usize); 4];
    for (idx, &(r, c)) in shape.iter().enumerate() {
        cells[idx] = ((top + r as isize) as usize, (left + c as isize) as usize);
    }
    cells.sort_unstable();

    let max_row = cells.iter().map(|&(r, _)| r).max().unwrap_or(0);
    let info = RealtimeLandingInfo {
        latency_ms: round_ties_even_digits(1000.0 * latency_s, 1),
        frames_per_row: fpr,
        rows_fallen_at_decision: fallen,
        outcome: outcome.to_owned(),
        lock_frame: frame,
        movement: movement.as_str().to_owned(),
        charge_frames: held,
        lock_height: HEIGHT - max_row,
    };

    let mut target_sorted = target.cells;
    target_sorted.sort_unstable();
    if cells == target_sorted {
        return (target.clone(), true, info);
    }

    let (after, lines) = drop_piece(board, piece, &cells);
    let landed = Placement {
        key: "missed".to_owned(),
        piece,
        rotation: -1,
        left: left as usize,
        cells,
        board: after,
        features: features_of(board, &after, lines),
    };
    (landed, false, info)
}

// ---------------------------------------------------------------------------
// Prompts, ADR 0010 information boundary, and piece stream
// ---------------------------------------------------------------------------

/// Tetris controller policy matching `play_tetris.py --agent`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TetrisAgent {
    Choice,
    Strategy,
    Score,
    Heuristic,
    Rules,
    Pruned,
    Random,
}

impl TetrisAgent {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Choice => "choice",
            Self::Strategy => "strategy",
            Self::Score => "score",
            Self::Heuristic => "heuristic",
            Self::Rules => "rules",
            Self::Pruned => "pruned",
            Self::Random => "random",
        }
    }

    pub const fn uses_model(self) -> bool {
        matches!(self, Self::Choice | Self::Strategy | Self::Score)
    }
}

impl fmt::Display for TetrisAgent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Build the standard state text for `choice` and `score` agents.
pub fn state_text(board: &Board, piece: Piece, dense: bool) -> String {
    let board_text = render_board(board, &[], dense);
    format!("{RULES}\n\nCurrent board:\n{board_text}\n\nPiece to place: {piece}")
}

/// Build the high-score strategy state text, refusing if the next-piece preview is hidden.
pub fn strategy_state(board: &Board, piece: Piece, status: Status) -> Result<String> {
    let Some(next_piece) = status.next_piece else {
        return Err(TetrisError::invalid(
            "The strategy agent needs a visible next-piece preview",
        ));
    };
    Ok(format!(
        "{RULES}\n\n{STRATEGY}\n\n\
Score {}, level {}, lines {}. Pieces since the last I: {}.\n\n\
Current board:\n{}\n\n\
Piece to place: {piece}. Next piece: {next_piece}.",
        status.score,
        status.level,
        status.lines,
        status.since_i,
        render_board(board, &[], false),
    ))
}

/// Whether this policy depends on the piece *after* the current piece (ADR 0010).
pub const fn needs_next_preview(agent: TetrisAgent, lookahead: bool) -> bool {
    matches!(agent, TetrisAgent::Strategy)
        || (lookahead && matches!(agent, TetrisAgent::Choice | TetrisAgent::Pruned))
}

/// Earliest legal decision timestamp under ADR 0010 (`one-preview-confirmed-board-v1`).
///
/// The piece itself enters preview at the previous spawn. Its landing board is
/// confirmed at the previous lock. The following piece enters preview only at
/// this piece's own spawn. No speculative future board is supplied.
pub fn decision_start(
    spawn_at: f64,
    previewed_at: f64,
    board_ready_at: f64,
    agent_free_at: f64,
    pipeline: bool,
    needs_preview: bool,
) -> f64 {
    let mut available = if pipeline { previewed_at } else { spawn_at };
    if needs_preview {
        available = available.max(spawn_at);
    }
    available.max(board_ready_at).max(agent_free_at)
}

/// Seeded 7-bag tetromino generator matching `play_tetris.py::bag_stream` bit-for-bit.
pub struct BagStream {
    rng: PythonRandom,
    bag: [Piece; 7],
    pos: usize,
}

impl BagStream {
    pub fn new(seed: i64) -> Self {
        Self {
            rng: PythonRandom::from_i64(seed),
            bag: Piece::ALL,
            pos: 7,
        }
    }
}

impl Iterator for BagStream {
    type Item = Piece;

    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.bag.len() {
            self.bag = Piece::ALL;
            self.rng.shuffle(&mut self.bag);
            self.pos = 0;
        }
        let piece = self.bag[self.pos];
        self.pos += 1;
        Some(piece)
    }
}

// ---------------------------------------------------------------------------
// Decision client trait & HTTP client implementation
// ---------------------------------------------------------------------------

/// API transport mode matching `play_tetris.py --api`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TetrisApi {
    Gateway,
    V2,
    V1,
}

impl TetrisApi {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gateway => "gateway",
            Self::V2 => "v2",
            Self::V1 => "v1",
        }
    }

    pub const fn default_port(self) -> u16 {
        match self {
            Self::Gateway => 8092,
            Self::V2 => 8091,
            Self::V1 => 8090,
        }
    }

    pub fn default_url(self) -> String {
        format!("http://127.0.0.1:{}", self.default_port())
    }
}

impl fmt::Display for TetrisApi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Summary client accounting reported in the final result JSON.
#[derive(Clone, Debug, PartialEq)]
pub struct ClientStats {
    pub api: TetrisApi,
    pub calls: usize,
    pub tokens: u64,
    pub seconds: f64,
}

/// Async decision client boundary implemented by both offline test fakes and
/// [`SidepullTetrisClient`] (`#[cfg(feature = "server")]`).
pub trait DecisionClient {
    fn decide(
        &mut self,
        state: &str,
        questions: &Map<String, Value>,
        keep: bool,
    ) -> impl Future<Output = Result<Map<String, Value>>> + Send;

    fn flush(&mut self) -> impl Future<Output = ()> + Send;

    fn close(&mut self) -> impl Future<Output = ()> + Send;

    fn clear_exchanges(&mut self);

    fn exchanges(&self) -> Vec<Value>;

    fn stats(&self) -> ClientStats;
}

/// HTTP decision client supporting `gateway` (`:8092`), native `/v2` (`:8091`), and
/// ordinary `/v1` (`:8090`) modes over `crate::validate::HttpClient`.
#[cfg(feature = "server")]
pub struct SidepullTetrisClient {
    http: HttpClient,
    api: TetrisApi,
    calls: usize,
    tokens: u64,
    seconds: f64,
    exchanges: Vec<Value>,
    pending: Vec<String>,
    kept: HashMap<String, String>,
    final_block: Option<u64>,
}

#[cfg(feature = "server")]
impl SidepullTetrisClient {
    pub fn new(base_url: &str, api: TetrisApi, timeout: Duration) -> Result<Self> {
        let http = HttpClient::from_origin(base_url, None, timeout)?;
        Ok(Self::from_http_client(http, api))
    }

    pub fn from_http_client(http: HttpClient, api: TetrisApi) -> Self {
        Self {
            http,
            api,
            calls: 0,
            tokens: 0,
            seconds: 0.0,
            exchanges: Vec::new(),
            pending: Vec::new(),
            kept: HashMap::new(),
            final_block: None,
        }
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    pub fn kept_count(&self) -> usize {
        self.kept.len()
    }

    pub fn cookie(&self, name: &str) -> Option<String> {
        self.http.cookie(name)
    }

    async fn fetch_final_block(&mut self) -> Result<u64> {
        if let Some(block) = self.final_block {
            return Ok(block);
        }
        let models = self.req("GET", "/v2/models", None).await?;
        let block = models
            .get("models")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(|m| m.get("capabilities"))
            .and_then(|c| c.get("readout_blocks"))
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                TetrisError::client("/v2/models response missing capabilities.readout_blocks[0]")
            })?;
        self.final_block = Some(block);
        Ok(block)
    }

    async fn req(&mut self, method: &str, path: &str, body: Option<&Value>) -> Result<Value> {
        let attempts = if self.api == TetrisApi::Gateway {
            1
        } else {
            20
        };
        for attempt in 0..attempts {
            let start = Instant::now();
            let resp = match method {
                "GET" => self.http.get(path).await?,
                "DELETE" => self.http.delete(path).await?,
                "POST" => {
                    let payload = body.cloned().unwrap_or(Value::Null);
                    self.http.post_json(path, &payload).await?
                }
                other => {
                    return Err(TetrisError::client(format!(
                        "unsupported HTTP method {other:?}"
                    )));
                }
            };
            let elapsed_ms = round_ties_even_digits(start.elapsed().as_secs_f64() * 1000.0, 1);
            let parsed = if resp.body.is_empty() {
                Value::Null
            } else {
                serde_json::from_slice::<Value>(&resp.body).unwrap_or(Value::Null)
            };
            self.exchanges.push(json!({
                "method": method,
                "path": path,
                "status": resp.status,
                "ms": elapsed_ms,
                "request": body.cloned().unwrap_or(Value::Null),
                "response": parsed,
            }));
            if resp.is_success() {
                return Ok(parsed);
            }
            if resp.status == 429 && attempt + 1 < attempts {
                tokio::time::sleep(Duration::from_millis(250)).await;
                continue;
            }
            let detail = resp.text();
            let message = format!("{method} {path} -> {}: {detail}", resp.status);
            if resp.status == 422
                && parsed
                    .get("error")
                    .and_then(|e| e.get("code"))
                    .and_then(Value::as_str)
                    == Some("budget_error")
            {
                return Err(TetrisError::budget(message));
            }
            return Err(TetrisError::client(message));
        }
        Err(TetrisError::client("unreachable retry exhaustion"))
    }
}

#[cfg(feature = "server")]
impl DecisionClient for SidepullTetrisClient {
    async fn decide(
        &mut self,
        state: &str,
        questions: &Map<String, Value>,
        keep: bool,
    ) -> Result<Map<String, Value>> {
        // Off the clock: one lookup per game, not part of any move.
        let final_block = if self.api == TetrisApi::V2 {
            self.fetch_final_block().await?
        } else {
            0
        };
        let start = Instant::now();
        match self.api {
            TetrisApi::Gateway => {
                let body = json!({
                    "state": state,
                    "questions": Value::Object(questions.clone()),
                });
                let resp = self.req("POST", "/v1/decisions", Some(&body)).await?;
                let tokens = resp["usage"]["input_tokens"].as_u64().ok_or_else(|| {
                    TetrisError::client("/v1/decisions missing usage.input_tokens")
                })?;
                if resp["usage"]["output_tokens"].as_u64().unwrap_or(0) != 0 {
                    return Err(TetrisError::client(
                        "gateway decision violated output_tokens == 0",
                    ));
                }
                let answers = resp
                    .get("answers")
                    .and_then(Value::as_object)
                    .cloned()
                    .ok_or_else(|| TetrisError::client("/v1/decisions missing answers"))?;
                self.tokens += tokens;
                self.calls += 1;
                self.seconds += start.elapsed().as_secs_f64();
                Ok(answers)
            }
            TetrisApi::V1 => {
                let mut answers = Map::new();
                let entries: Vec<(String, Value)> = questions
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                for chunk in entries.chunks(32) {
                    let mut batch = Map::with_capacity(chunk.len());
                    for (k, v) in chunk {
                        batch.insert(k.clone(), v.clone());
                    }
                    let body = json!({
                        "state": state,
                        "questions": Value::Object(batch),
                    });
                    let resp = self.req("POST", "/v1/decisions", Some(&body)).await?;
                    let tokens = resp["usage"]["input_tokens"].as_u64().ok_or_else(|| {
                        TetrisError::client("/v1/decisions missing usage.input_tokens")
                    })?;
                    if resp["usage"]["output_tokens"].as_u64().unwrap_or(0) != 0 {
                        return Err(TetrisError::client(
                            "v1 decision violated output_tokens == 0",
                        ));
                    }
                    let batch_answers = resp
                        .get("answers")
                        .and_then(Value::as_object)
                        .ok_or_else(|| TetrisError::client("/v1/decisions missing answers"))?;
                    for (k, v) in batch_answers {
                        answers.insert(k.clone(), v.clone());
                    }
                    self.tokens += tokens;
                    self.calls += 1;
                }
                self.seconds += start.elapsed().as_secs_f64();
                Ok(answers)
            }
            TetrisApi::V2 => {
                let snap_id = if keep && let Some(existing) = self.kept.get(state) {
                    existing.clone()
                } else {
                    let create_body = json!({
                        "input": {"kind": "context", "state": state},
                        "checkpoints": [final_block],
                        "persistence": "memory",
                        "ttl_seconds": if keep { 3600 } else { 300 },
                    });
                    let snap = self
                        .req("POST", "/v2/snapshots", Some(&create_body))
                        .await?;
                    let id = snap
                        .get("snapshots")
                        .and_then(Value::as_array)
                        .and_then(|arr| arr.first())
                        .and_then(|row| row.get("id"))
                        .and_then(Value::as_str)
                        .ok_or_else(|| {
                            TetrisError::client("/v2/snapshots missing snapshots[0].id")
                        })?
                        .to_owned();
                    if keep {
                        self.kept.insert(state.to_owned(), id.clone());
                    } else {
                        self.pending.push(id.clone());
                    }
                    id
                };

                let mut answers = Map::new();
                let entries: Vec<(String, Value)> = questions
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                for chunk in entries.chunks(32) {
                    let mut batch = Map::with_capacity(chunk.len());
                    for (k, v) in chunk {
                        batch.insert(k.clone(), v.clone());
                    }
                    let body = json!({
                        "snapshot": {"id": snap_id, "relationship": "followup"},
                        "questions": Value::Object(batch),
                        "readout": {"completed_blocks": final_block},
                    });
                    let resp = self.req("POST", "/v2/decisions", Some(&body)).await?;
                    let tokens = resp["usage"]["input_tokens"].as_u64().ok_or_else(|| {
                        TetrisError::client("/v2/decisions missing usage.input_tokens")
                    })?;
                    if resp["usage"]["output_tokens"].as_u64().unwrap_or(0) != 0 {
                        return Err(TetrisError::client(
                            "v2 decision violated output_tokens == 0",
                        ));
                    }
                    let batch_answers = resp
                        .get("answers")
                        .and_then(Value::as_object)
                        .ok_or_else(|| TetrisError::client("/v2/decisions missing answers"))?;
                    for (k, v) in batch_answers {
                        answers.insert(k.clone(), v.clone());
                    }
                    self.tokens += tokens;
                    self.calls += 1;
                }
                self.seconds += start.elapsed().as_secs_f64();
                Ok(answers)
            }
        }
    }

    async fn flush(&mut self) {
        let pending = std::mem::take(&mut self.pending);
        for snap_id in pending {
            let _ = self
                .req("DELETE", &format!("/v2/snapshots/{snap_id}"), None)
                .await;
        }
    }

    async fn close(&mut self) {
        let kept_ids: Vec<String> = self.kept.drain().map(|(_, id)| id).collect();
        self.pending.extend(kept_ids);
        self.flush().await;
        self.http.clear_cookies();
    }

    fn clear_exchanges(&mut self) {
        self.exchanges.clear();
    }

    fn exchanges(&self) -> Vec<Value> {
        self.exchanges.clone()
    }

    fn stats(&self) -> ClientStats {
        ClientStats {
            api: self.api,
            calls: self.calls,
            tokens: self.tokens,
            seconds: self.seconds,
        }
    }
}

// ---------------------------------------------------------------------------
// Decision controllers (choice, strategy, score, lookahead, baselines)
// ---------------------------------------------------------------------------

/// Choice knockout over `cands` in balanced groups of at most 26 options, halving on `BudgetError`.
pub async fn knockout<C, F>(
    client: &mut C,
    state: &str,
    instructions: &str,
    cands: &[Placement],
    describe_fn: F,
    keep: bool,
) -> Result<(Placement, String, Value)>
where
    C: DecisionClient,
    F: Fn(&Placement) -> String,
{
    if cands.is_empty() {
        return Err(TetrisError::invalid(
            "knockout requires non-empty candidates",
        ));
    }
    let by_key: HashMap<&str, &Placement> = cands.iter().map(|p| (p.key.as_str(), p)).collect();

    let build_question = |group: &[&Placement]| -> Value {
        let mut criteria = Map::with_capacity(group.len());
        for p in group {
            criteria.insert(p.key.clone(), Value::String(describe_fn(p)));
        }
        json!({
            "type": "choice",
            "instructions": instructions,
            "criteria": Value::Object(criteria),
        })
    };

    let mut size = 26usize;
    let (groups, answers) = loop {
        let count = cands.len().div_ceil(size);
        let groups: Vec<Vec<&Placement>> = if count > 1 {
            (0..count)
                .map(|i| cands.iter().skip(i).step_by(count).collect())
                .collect()
        } else {
            vec![cands.iter().collect()]
        };
        let mut questions = Map::with_capacity(groups.len());
        for (i, group) in groups.iter().enumerate() {
            questions.insert(format!("g{i}"), build_question(group));
        }
        match client.decide(state, &questions, keep).await {
            Ok(answers) => break (groups, answers),
            Err(err @ TetrisError::Budget(_)) => {
                if size <= 4 {
                    return Err(err);
                }
                size /= 2;
            }
            Err(err) => return Err(err),
        }
    };

    let mut rounds = Vec::with_capacity(groups.len() + 1);
    let mut winners: Vec<&Placement> = Vec::with_capacity(groups.len());
    for (i, group) in groups.iter().enumerate() {
        let gname = format!("g{i}");
        let ans = answers
            .get(&gname)
            .ok_or_else(|| TetrisError::client(format!("missing answer for {gname}")))?;
        let choice = ans
            .get("choice")
            .and_then(Value::as_str)
            .ok_or_else(|| TetrisError::client(format!("answer for {gname} missing choice")))?;
        let winner = by_key.get(choice).copied().ok_or_else(|| {
            TetrisError::client(format!(
                "answer for {gname} chose unknown option {choice:?}"
            ))
        })?;
        winners.push(winner);
        rounds.push(json!({
            "name": gname,
            "options": group.iter().map(|p| p.key.as_str()).collect::<Vec<_>>(),
            "probabilities": ans["probabilities"],
            "choice": choice,
        }));
    }

    if winners.len() == 1 {
        let conf = answers["g0"]["confidence"].as_f64().unwrap_or(0.0);
        return Ok((
            winners[0].clone(),
            format!("conf {conf:.3}"),
            json!({"rounds": rounds}),
        ));
    }

    let mut final_questions = Map::with_capacity(1);
    final_questions.insert("final".to_owned(), build_question(&winners));
    let final_answers = client.decide(state, &final_questions, keep).await?;
    let final_ans = final_answers
        .get("final")
        .ok_or_else(|| TetrisError::client("missing answer for final round"))?;
    let final_choice = final_ans
        .get("choice")
        .and_then(Value::as_str)
        .ok_or_else(|| TetrisError::client("final answer missing choice"))?;
    let final_pick = by_key.get(final_choice).copied().ok_or_else(|| {
        TetrisError::client(format!("final round chose unknown option {final_choice:?}"))
    })?;
    let final_conf = final_ans["confidence"].as_f64().unwrap_or(0.0);
    rounds.push(json!({
        "name": "final",
        "options": winners.iter().map(|p| p.key.as_str()).collect::<Vec<_>>(),
        "probabilities": final_ans["probabilities"],
        "choice": final_choice,
    }));
    Ok((
        final_pick.clone(),
        format!("knockout {}, conf {final_conf:.3}", groups.len()),
        json!({"rounds": rounds}),
    ))
}

/// Choice agent over legal placements (or two-move plans when `plan_parts` is supplied).
#[allow(clippy::too_many_arguments)]
pub async fn choose_choice<C: DecisionClient>(
    client: &mut C,
    board: &Board,
    piece: Piece,
    cands: &[Placement],
    compact: bool,
    static_state: bool,
    dense: bool,
    plan_parts: Option<&HashMap<String, Plan>>,
) -> Result<(Placement, String, Value)> {
    let mut instructions = if let Some(parts) = plan_parts {
        let upcoming = parts
            .values()
            .next()
            .map(|(_, second)| second.piece)
            .ok_or_else(|| TetrisError::invalid("plan_parts must not be empty"))?;
        format!(
            "Pick a two-move plan: where to drop the {piece} piece now and the \
next {upcoming} piece after it. Prefer plans that clear lines, \
create no new holes, and keep the stack low and flat."
        )
    } else {
        format!(
            "Pick where to drop the {piece} piece. Prefer placements that clear \
lines, create no new holes, and keep the stack low and flat."
        )
    };

    let describe_fn = |p: &Placement| -> String {
        if let Some(parts) = plan_parts {
            describe_plan(p, parts)
        } else if compact {
            describe_compact(p)
        } else {
            describe(p)
        }
    };

    if static_state {
        let board_text = render_board(board, &[], dense);
        instructions =
            format!("Current board:\n{board_text}\n\nPiece to place: {piece}\n\n{instructions}");
        return knockout(client, RULES, &instructions, cands, describe_fn, true).await;
    }
    let state = state_text(board, piece, dense);
    knockout(client, &state, &instructions, cands, describe_fn, false).await
}

/// High-score strategy agent (requires visible next-piece preview in `status`).
pub async fn choose_strategy<C: DecisionClient>(
    client: &mut C,
    board: &Board,
    piece: Piece,
    cands: &[Placement],
    status: Status,
    rules: bool,
) -> Result<(Placement, String, Value)> {
    let instructions = format!(
        "Pick where to drop the {piece} piece to maximize the final score, \
following the strategy in the state."
    );
    let kept = if rules {
        strategy_filter(board, cands)
    } else {
        cands.to_vec()
    };
    if kept.len() == 1 {
        return Ok((
            kept[0].clone(),
            "rules left one".to_owned(),
            json!({"kept": [kept[0].key]}),
        ));
    }
    let state = strategy_state(board, piece, status)?;
    let (pick, note, mut detail) = knockout(
        client,
        &state,
        &instructions,
        &kept,
        |p| describe_strategic(p, status),
        false,
    )
    .await?;
    if let Some(obj) = detail.as_object_mut() {
        obj.insert(
            "kept".to_owned(),
            json!(kept.iter().map(|p| p.key.as_str()).collect::<Vec<_>>()),
        );
    }
    Ok((
        pick,
        format!("{}/{} kept, {note}", kept.len(), cands.len()),
        detail,
    ))
}

/// Score agent: asks one Score question per placement with candidate cells drawn as `'@'`.
pub async fn choose_score<C: DecisionClient>(
    client: &mut C,
    board: &Board,
    piece: Piece,
    cands: &[Placement],
    hints: bool,
) -> Result<(Placement, String, Value)> {
    let state = state_text(board, piece, false);
    let mut questions = Map::with_capacity(cands.len());
    for p in cands {
        let mut text = format!(
            "The {piece} piece is dropped as a candidate move. Its cells are \
marked '@' in the board below (before any rows clear). Rate how \
good this move is for the rest of the game.\n\n{}",
            render_board(&drop_only(board, p), &p.cells, false)
        );
        if hints {
            text.push_str(&format!("\n\nOutcome: {}", describe(p)));
        }
        questions.insert(
            p.key.clone(),
            json!({
                "type": "score",
                "instructions": text,
                "criteria": SCORE_LEVELS,
            }),
        );
    }
    let answers = client.decide(&state, &questions, false).await?;
    let mut score_map = Map::with_capacity(cands.len());
    let mut prob_map = Map::with_capacity(cands.len());
    for p in cands {
        let ans = answers
            .get(&p.key)
            .ok_or_else(|| TetrisError::client(format!("missing score answer for {}", p.key)))?;
        let s = ans
            .get("score")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
            .ok_or_else(|| TetrisError::client(format!("invalid score for {}", p.key)))?;
        score_map.insert(p.key.clone(), json!(s));
        prob_map.insert(p.key.clone(), ans["probabilities"].clone());
    }
    let best = best_candidate_by(cands, |p| {
        score_map[&p.key].as_f64().unwrap_or(f64::NEG_INFINITY)
    });
    let best_score = score_map[&best.key].as_f64().unwrap_or(0.0);
    Ok((
        best,
        format!("score {best_score:.3}"),
        json!({
            "scores": Value::Object(score_map),
            "probabilities": Value::Object(prob_map),
        }),
    ))
}

/// Configuration options for running a Tetris game (`sidepull play-tetris`).
#[derive(Clone, Debug)]
pub struct PlayTetrisOptions {
    pub agent: TetrisAgent,
    pub url: Option<String>,
    pub api: TetrisApi,
    pub seed: i64,
    pub max_pieces: usize,
    pub hints: bool,
    pub rules: bool,
    pub realtime: bool,
    pub start_level: usize,
    pub prune: bool,
    pub compact: bool,
    pub lookahead: bool,
    pub movement: MovementMode,
    pub tap_hz: f64,
    pub static_state: bool,
    pub dense_board: bool,
    pub nes_delays: bool,
    pub pipeline: bool,
    pub watch: bool,
    pub delay: f64,
    pub verbose: bool,
    pub trace: Option<PathBuf>,
    pub timeout_secs: f64,
}

impl Default for PlayTetrisOptions {
    fn default() -> Self {
        Self {
            agent: TetrisAgent::Choice,
            url: None,
            api: TetrisApi::Gateway,
            seed: 0,
            max_pieces: 200,
            hints: false,
            rules: false,
            realtime: false,
            start_level: 0,
            prune: false,
            compact: false,
            lookahead: false,
            movement: MovementMode::Das,
            tap_hz: 15.0,
            static_state: false,
            dense_board: false,
            nes_delays: false,
            pipeline: false,
            watch: false,
            delay: 0.0,
            verbose: false,
            trace: None,
            timeout_secs: 60.0,
        }
    }
}

impl PlayTetrisOptions {
    pub fn resolved_url(&self) -> String {
        self.url.clone().unwrap_or_else(|| self.api.default_url())
    }
}

/// Two-move receding-horizon planner (refuses when next-piece preview is hidden).
pub async fn choose_plan<C: DecisionClient>(
    options: &PlayTetrisOptions,
    client: Option<&mut C>,
    rng: &mut PythonRandom,
    board: &Board,
    piece: Piece,
    status: Status,
) -> Result<(Placement, String, Value)> {
    let Some(upcoming) = status.next_piece else {
        return Err(TetrisError::invalid(
            "Two-move planning needs a visible next-piece preview",
        ));
    };
    let (plans, parts) = two_move_plans(board, piece, upcoming);
    if plans.is_empty() {
        let cands = placements(board, piece);
        return Ok((
            best_candidate_by(&cands, heuristic_value),
            "no plan survives".to_owned(),
            json!({}),
        ));
    }
    let kept = prune(&plans);
    let plan_options: Vec<Value> = kept
        .iter()
        .map(|p| {
            let (first, _) = &parts[&p.key];
            json!({
                "key": p.key,
                "first_move": first.key,
                "cells": first.cells,
                "description": describe_plan(p, &parts),
            })
        })
        .collect();
    let mut detail = Map::new();
    detail.insert("plans".to_owned(), json!(plans.len()));
    detail.insert(
        "kept".to_owned(),
        json!(kept.iter().map(|p| p.key.as_str()).collect::<Vec<_>>()),
    );
    detail.insert("plan_options".to_owned(), Value::Array(plan_options));

    if kept.len() == 1 {
        let plan = &kept[0];
        detail.insert("plan".to_owned(), json!(plan.key));
        return Ok((
            parts[&plan.key].0.clone(),
            "plan pruned to one".to_owned(),
            Value::Object(detail),
        ));
    }
    if options.agent == TetrisAgent::Pruned || client.is_none() {
        let plan = rng.choice(&kept).unwrap();
        detail.insert("plan".to_owned(), json!(plan.key));
        return Ok((
            parts[&plan.key].0.clone(),
            "plan, random".to_owned(),
            Value::Object(detail),
        ));
    }
    let (chosen, note, more) = choose_choice(
        client.unwrap(),
        board,
        piece,
        &kept,
        options.compact,
        options.static_state,
        options.dense_board,
        Some(&parts),
    )
    .await?;
    if let Some(more_obj) = more.as_object() {
        for (k, v) in more_obj {
            detail.insert(k.clone(), v.clone());
        }
    }
    detail.insert("plan".to_owned(), json!(chosen.key));
    Ok((
        parts[&chosen.key].0.clone(),
        format!("plan {}, {note}", chosen.key),
        Value::Object(detail),
    ))
}

/// Dispatch one move choice according to `options.agent`.
pub async fn choose<C: DecisionClient>(
    options: &PlayTetrisOptions,
    client: Option<&mut C>,
    rng: &mut PythonRandom,
    board: &Board,
    piece: Piece,
    cands: &[Placement],
    status: Status,
) -> Result<(Placement, String, Value)> {
    if options.lookahead && matches!(options.agent, TetrisAgent::Choice | TetrisAgent::Pruned) {
        return choose_plan(options, client, rng, board, piece, status).await;
    }
    let working_owned: Vec<Placement>;
    let working: &[Placement] = if options.prune
        && !matches!(
            options.agent,
            TetrisAgent::Heuristic | TetrisAgent::Random | TetrisAgent::Rules
        ) {
        let kept = prune(cands);
        if kept.len() == 1 {
            return Ok((kept[0].clone(), "pruned to one".to_owned(), json!({})));
        }
        working_owned = kept;
        &working_owned
    } else {
        cands
    };
    if working.len() == 1 {
        return Ok((working[0].clone(), "forced".to_owned(), json!({})));
    }
    match options.agent {
        TetrisAgent::Random => Ok((
            rng.choice(working).unwrap().clone(),
            String::new(),
            json!({}),
        )),
        TetrisAgent::Pruned => {
            let pruned = prune(working);
            Ok((
                rng.choice(&pruned).unwrap().clone(),
                "pruned, random".to_owned(),
                json!({}),
            ))
        }
        TetrisAgent::Rules => {
            let kept = strategy_filter(board, working);
            Ok((
                rng.choice(&kept).unwrap().clone(),
                format!("{}/{} kept", kept.len(), working.len()),
                json!({}),
            ))
        }
        TetrisAgent::Heuristic => Ok((
            best_candidate_by(working, heuristic_value),
            String::new(),
            json!({}),
        )),
        TetrisAgent::Choice => match client {
            None => Ok((
                best_candidate_by(working, heuristic_value),
                String::new(),
                json!({}),
            )),
            Some(c) => {
                choose_choice(
                    c,
                    board,
                    piece,
                    working,
                    options.compact,
                    options.static_state,
                    options.dense_board,
                    None,
                )
                .await
            }
        },
        TetrisAgent::Strategy => match client {
            None => Ok((
                best_candidate_by(working, heuristic_value),
                String::new(),
                json!({}),
            )),
            Some(c) => choose_strategy(c, board, piece, working, status, options.rules).await,
        },
        TetrisAgent::Score => match client {
            None => Ok((
                best_candidate_by(working, heuristic_value),
                String::new(),
                json!({}),
            )),
            Some(c) => choose_score(c, board, piece, working, options.hints).await,
        },
    }
}

// ---------------------------------------------------------------------------
// Game loop, deterministic hooks, and exact JSONL replay trace writer
// ---------------------------------------------------------------------------

/// Clock and observation hooks for deterministic offline ADR 0010 testing.
pub trait GameHooks {
    fn monotonic(&mut self) -> f64;
    fn unix_time(&mut self) -> f64;
    fn on_enumerate_candidates(&mut self) {}
    fn on_choose_observe(&mut self, _status: Status) {}
    fn on_choose_complete(&mut self) {}
    fn on_flush_complete(&mut self) {}
}

/// Real wall-clock hooks used during normal play.
pub struct SystemHooks {
    started: Instant,
}

impl Default for SystemHooks {
    fn default() -> Self {
        Self {
            started: Instant::now(),
        }
    }
}

impl GameHooks for SystemHooks {
    fn monotonic(&mut self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    fn unix_time(&mut self) -> f64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64()
    }
}

#[allow(clippy::too_many_arguments)]
fn build_move_record(
    number: usize,
    piece: Piece,
    before: &Board,
    cands: &[Placement],
    pick: &Placement,
    note: &str,
    detail: &Value,
    best: &Placement,
    lines_total: usize,
    ms: f64,
    exchanges: Vec<Value>,
    status: Status,
    score_total: usize,
    landed: &Placement,
    timing: Option<Value>,
) -> Value {
    let candidates: Vec<Value> = cands
        .iter()
        .map(|p| {
            json!({
                "key": p.key,
                "rotation": p.rotation,
                "left": p.left,
                "cells": p.cells,
                "description": describe(p),
                "features": p.features,
                "heuristic": round_ties_even_digits(heuristic_value(p), 4),
            })
        })
        .collect();
    json!({
        "landed": landed.key,
        "landed_cells": landed.cells,
        "landed_features": landed.features,
        "realtime": timing.unwrap_or(Value::Null),
        "next_piece": status.next_piece.map(Piece::as_str),
        "level": status.level,
        "points": score_total.saturating_sub(status.score),
        "score_total": score_total,
        "type": "move",
        "move": number,
        "piece": piece.as_str(),
        "board_before": board_to_strings(before),
        "candidates": candidates,
        "pick": pick.key,
        "heuristic_pick": best.key,
        "note": note,
        "detail": detail,
        "lines_cleared": landed.features.lines,
        "lines_total": lines_total,
        "board_after": board_to_strings(&landed.board),
        "ms": round_ties_even_digits(ms, 1),
        "exchanges": exchanges,
    })
}

fn show_move(
    options: &PlayTetrisOptions,
    n: usize,
    piece: Piece,
    pick: &Placement,
    candidate_count: usize,
    note: &str,
    lines: usize,
) {
    let f = pick.features;
    if options.watch {
        print!("\x1b[2J\x1b[H");
        println!(
            "{}  piece #{n} {piece} -> {} ({candidate_count} options) {note}",
            options.agent, pick.key
        );
        println!(
            "lines {lines}  holes {}  height {}\n",
            f.holes, f.max_height
        );
        println!("{}", render_board(&pick.board, &[], false));
        let _ = io::stdout().flush();
        if options.delay > 0.0 && options.delay.is_finite() {
            std::thread::sleep(std::time::Duration::from_secs_f64(options.delay));
        }
    } else if options.verbose {
        println!(
            "#{n:4} {piece} -> {:<6} lines={lines:3} holes={:2} h={:2} {note}",
            pick.key, f.holes, f.max_height
        );
    }
}

/// Run a full Tetris game using the seeded 7-bag piece stream and system clock.
pub async fn run_game<C: DecisionClient>(
    options: &PlayTetrisOptions,
    client: Option<&mut C>,
) -> Result<Value> {
    let mut hooks = SystemHooks::default();
    let pieces = BagStream::new(options.seed);
    run_game_with_hooks(options, client, pieces, &mut hooks).await
}

/// Run a Tetris game with injectable piece stream and deterministic hooks (ADR 0010 testing).
pub async fn run_game_with_hooks<C, I, H>(
    options: &PlayTetrisOptions,
    mut client: Option<&mut C>,
    mut pieces: I,
    hooks: &mut H,
) -> Result<Value>
where
    C: DecisionClient,
    I: Iterator<Item = Piece>,
    H: GameHooks,
{
    if !options.tap_hz.is_finite() || options.tap_hz <= 0.0 {
        return Err(TetrisError::invalid(
            "--tap-hz must be a positive finite number",
        ));
    }
    if !options.delay.is_finite() || options.delay < 0.0 {
        return Err(TetrisError::invalid(
            "--delay must be a nonnegative finite number",
        ));
    }

    let mut rng = PythonRandom::from_i64(options.seed.wrapping_add(1));
    let Some(mut upcoming) = pieces.next() else {
        return Err(TetrisError::invalid("piece stream is empty"));
    };
    let mut board = empty_board();
    let mut lines = 0usize;
    let mut placed = 0usize;
    let mut agree = 0usize;
    let mut score = 0usize;
    let mut tetrises = 0usize;
    let mut since_i = 0usize;
    let mut missed = 0usize;

    let mut spawn_at = 0.0_f64;
    let mut agent_free_at = 0.0_f64;
    let mut previewed_at = 0.0_f64;
    let mut board_ready_at = 0.0_f64;
    let mut last_pause = 0usize;
    let t0 = hooks.monotonic();

    let agent_label = if options.agent == TetrisAgent::Score && options.hints {
        format!("{}+hints", options.agent)
    } else {
        options.agent.as_str().to_owned()
    };

    let mut trace_file = if let Some(trace_path) = &options.trace {
        if let Some(parent) = trace_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let mut file = File::create(trace_path)?;
        let url_val = if client.is_some() {
            Value::String(options.resolved_url())
        } else {
            Value::Null
        };
        let api_val = client
            .as_ref()
            .map(|c| Value::String(c.stats().api.as_str().to_owned()))
            .unwrap_or(Value::Null);
        let header = json!({
            "type": "game",
            "agent": options.agent.as_str(),
            "hints": options.hints,
            "seed": options.seed,
            "max_pieces": options.max_pieces,
            "width": WIDTH,
            "height": HEIGHT,
            "url": url_val,
            "api": api_val,
            "rules": RULES,
            "realtime": options.realtime,
            "start_level": options.start_level,
            "information_rules": INFORMATION_RULES,
            "preview_pieces": 1,
            "pipeline": options.pipeline,
            "lookahead": options.lookahead,
            "started": hooks.unix_time(),
        });
        writeln!(
            file,
            "{}",
            serde_json::to_string(&header)
                .map_err(|err| TetrisError::invalid(format!("JSON error: {err}")))?
        )?;
        Some(file)
    } else {
        None
    };

    let game_outcome: Result<Value> = async {
        while placed < options.max_pieces {
            let piece = upcoming;
            let next_after = pieces.next();
            let level = options.start_level.max(lines / 10);
            let start = decision_start(
                spawn_at,
                previewed_at,
                board_ready_at,
                agent_free_at,
                options.pipeline,
                needs_next_preview(options.agent, options.lookahead),
            );
            // ADR 0010: the simulator owns the stream; the controller only receives
            // information legally visible at its scheduled decision start.
            let preview_visible = !options.realtime || start >= spawn_at;
            let status = Status {
                score,
                level,
                lines,
                next_piece: if preview_visible { next_after } else { None },
                since_i,
            };

            let move_t0 = hooks.monotonic();
            hooks.on_enumerate_candidates();
            let cands = placements(&board, piece);
            if cands.is_empty() || (options.realtime && !spawn_fits(&board, piece)) {
                break;
            }
            if let Some(c) = client.as_deref_mut() {
                c.clear_exchanges();
            }
            hooks.on_choose_observe(status);
            let (pick, mut note, detail) = choose(
                options,
                client.as_deref_mut(),
                &mut rng,
                &board,
                piece,
                &cands,
                status,
            )
            .await?;
            hooks.on_choose_complete();
            let latency = hooks.monotonic() - move_t0;
            if let Some(c) = client.as_deref_mut() {
                c.flush().await;
            }
            hooks.on_flush_complete();
            let occupied = hooks.monotonic() - move_t0;

            let (landed, matched_target, timing_json) = if options.realtime {
                let decided = start + latency;
                let late_by = (decided - spawn_at).max(0.0);
                let head = ((spawn_at - decided) * FPS).floor() as isize;
                let charge = head.clamp(0, DAS_DELAY.min(last_pause) as isize) as usize;
                let (landed, matched, rt_info) = realtime_landing(
                    &board,
                    &pick,
                    late_by,
                    level,
                    options.movement,
                    options.tap_hz,
                    charge,
                );
                if !matched {
                    missed += 1;
                }
                let delay = if options.nes_delays {
                    entry_delay(rt_info.lock_height)
                        + if landed.features.lines > 0 {
                            LINE_CLEAR_FRAMES
                        } else {
                            0
                        }
                } else {
                    0
                };
                let mut timing_obj = serde_json::to_value(&rt_info)
                    .map_err(|err| TetrisError::invalid(format!("JSON error: {err}")))?;
                if let Some(map) = timing_obj.as_object_mut() {
                    map.insert(
                        "compute_ms".to_owned(),
                        json!(round_ties_even_digits(1000.0 * latency, 1)),
                    );
                    map.insert(
                        "head_start_ms".to_owned(),
                        json!(round_ties_even_digits(1000.0 * (spawn_at - start), 1)),
                    );
                    map.insert(
                        "spawn_s".to_owned(),
                        json!(round_ties_even_digits(spawn_at, 4)),
                    );
                    map.insert(
                        "decision_start_s".to_owned(),
                        json!(round_ties_even_digits(start, 6)),
                    );
                    map.insert(
                        "decision_ready_s".to_owned(),
                        json!(round_ties_even_digits(decided, 6)),
                    );
                    map.insert(
                        "board_available_s".to_owned(),
                        json!(round_ties_even_digits(board_ready_at, 6)),
                    );
                    map.insert(
                        "piece_available_s".to_owned(),
                        json!(round_ties_even_digits(previewed_at, 6)),
                    );
                    map.insert(
                        "next_piece_available_s".to_owned(),
                        json!(round_ties_even_digits(spawn_at, 6)),
                    );
                    map.insert("next_piece_visible".to_owned(), json!(preview_visible));
                    map.insert(
                        "cleanup_ms".to_owned(),
                        json!(round_ties_even_digits(1000.0 * (occupied - latency), 1)),
                    );
                }
                agent_free_at = start + occupied;
                previewed_at = spawn_at;
                last_pause = delay;
                board_ready_at = spawn_at + rt_info.lock_frame as f64 / FPS;
                spawn_at = board_ready_at + delay as f64 / FPS;
                (landed, matched, Some(timing_obj))
            } else {
                (pick.clone(), true, None)
            };

            let best = best_candidate_by(&cands, heuristic_value);
            if pick.key == best.key {
                agree += 1;
            }
            score += nes_points(landed.features.lines, level);
            if landed.features.lines == 4 {
                tetrises += 1;
            }
            since_i = if piece == Piece::I { 0 } else { since_i + 1 };
            lines += landed.features.lines;
            placed += 1;

            if let Some(file) = trace_file.as_mut() {
                let exchanges = client.as_ref().map(|c| c.exchanges()).unwrap_or_default();
                let record = build_move_record(
                    placed,
                    piece,
                    &board,
                    &cands,
                    &pick,
                    &note,
                    &detail,
                    &best,
                    lines,
                    1000.0 * latency,
                    exchanges,
                    status,
                    score,
                    &landed,
                    timing_json.clone(),
                );
                writeln!(
                    file,
                    "{}",
                    serde_json::to_string(&record)
                        .map_err(|err| TetrisError::invalid(format!("JSON error: {err}")))?
                )?;
                file.flush()?;
            }

            board = landed.board;
            if !matched_target {
                let rt_out = timing_json
                    .as_ref()
                    .and_then(|t| t.get("outcome"))
                    .and_then(Value::as_str)
                    .unwrap_or("missed");
                note = format!("MISSED {}: {rt_out}", pick.key);
            }
            show_move(options, placed, piece, &landed, cands.len(), &note, lines);

            match next_after {
                Some(next_piece) => upcoming = next_piece,
                None => break,
            }
        }

        let mut result = Map::new();
        result.insert("agent".to_owned(), json!(agent_label));
        result.insert("seed".to_owned(), json!(options.seed));
        result.insert("pieces".to_owned(), json!(placed));
        result.insert("lines".to_owned(), json!(lines));
        result.insert("score".to_owned(), json!(score));
        result.insert("tetrises".to_owned(), json!(tetrises));
        result.insert("topped_out".to_owned(), json!(placed < options.max_pieces));
        result.insert("realtime".to_owned(), json!(options.realtime));
        result.insert("start_level".to_owned(), json!(options.start_level));
        result.insert("missed_moves".to_owned(), json!(missed));
        result.insert("prune".to_owned(), json!(options.prune));
        result.insert("compact".to_owned(), json!(options.compact));
        result.insert("nes_delays".to_owned(), json!(options.nes_delays));
        result.insert("pipeline".to_owned(), json!(options.pipeline));
        result.insert("static_state".to_owned(), json!(options.static_state));
        result.insert("movement".to_owned(), json!(options.movement.as_str()));
        result.insert("lookahead".to_owned(), json!(options.lookahead));
        result.insert("tap_hz".to_owned(), json!(options.tap_hz));
        result.insert("dense_board".to_owned(), json!(options.dense_board));
        result.insert("information_rules".to_owned(), json!(INFORMATION_RULES));
        result.insert(
            "heuristic_agreement".to_owned(),
            json!(round_ties_even_digits(
                agree as f64 / placed.max(1) as f64,
                3
            )),
        );
        result.insert(
            "wall_s".to_owned(),
            json!(round_ties_even_digits(hooks.monotonic() - t0, 1)),
        );

        if let Some(c) = client.as_ref() {
            let stats = c.stats();
            result.insert("api".to_owned(), json!(stats.api.as_str()));
            result.insert("requests".to_owned(), json!(stats.calls));
            result.insert("input_tokens".to_owned(), json!(stats.tokens));
            result.insert(
                "decision_client_s".to_owned(),
                json!(round_ties_even_digits(stats.seconds, 3)),
            );
            result.insert(
                "model_s".to_owned(),
                json!(round_ties_even_digits(stats.seconds, 1)),
            );
        }

        if let Some(file) = trace_file.as_mut() {
            let mut result_row = Map::with_capacity(result.len() + 1);
            result_row.insert("type".to_owned(), json!("result"));
            for (k, v) in &result {
                result_row.insert(k.clone(), v.clone());
            }
            writeln!(
                file,
                "{}",
                serde_json::to_string(&Value::Object(result_row))
                    .map_err(|err| TetrisError::invalid(format!("JSON error: {err}")))?
            )?;
            file.flush()?;
        }

        Ok(Value::Object(result))
    }
    .await;

    if let Some(c) = client {
        c.close().await;
    }

    game_outcome
}

/// Entry point for `sidepull play-tetris` using [`SidepullTetrisClient`].
#[cfg(feature = "server")]
pub async fn play_tetris(options: &PlayTetrisOptions) -> Result<Value> {
    if !options.timeout_secs.is_finite() || options.timeout_secs <= 0.0 {
        return Err(TetrisError::invalid(
            "--timeout must be a positive finite number",
        ));
    }
    if options.agent.uses_model() {
        let url = options.resolved_url();
        let mut client = SidepullTetrisClient::new(
            &url,
            options.api,
            Duration::from_secs_f64(options.timeout_secs),
        )?;
        crate::research::service_preflight(
            "play-tetris",
            format_args!("Score moves for up to {} pieces", options.max_pieces),
        );
        run_game(options, Some(&mut client)).await
    } else {
        run_game::<SidepullTetrisClient>(options, None).await
    }
}
