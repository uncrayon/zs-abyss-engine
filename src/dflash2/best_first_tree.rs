use super::{DraftTreeNode, SelectorLattice};
use std::{cmp::Ordering, collections::BinaryHeap};

struct Edge {
    path_log_prob: f64,
    conditional_prob: f32,
    parent: usize,
    depth: usize,
    rank: usize,
    token: u32,
}

impl Ord for Edge {
    fn cmp(&self, other: &Self) -> Ordering {
        self.path_log_prob.total_cmp(&other.path_log_prob)
            .then_with(|| other.depth.cmp(&self.depth))
            .then_with(|| other.token.cmp(&self.token))
            .then_with(|| other.parent.cmp(&self.parent))
            .then_with(|| other.rank.cmp(&self.rank))
    }
}

impl PartialOrd for Edge {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Edge {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Edge {}

pub(crate) fn build_exact(lattice: &SelectorLattice, anchor: u32) -> Option<Vec<DraftTreeNode>> {
    if lattice.block_size != 8 || lattice.top_k != 16 {
        return None;
    }
    build(lattice, anchor, 8)
}

fn build(lattice: &SelectorLattice, anchor: u32, node_budget: usize) -> Option<Vec<DraftTreeNode>> {
    let k = lattice.top_k;
    let row_width = k.checked_mul(k)?;
    if k == 0 || lattice.block_size < 2 || node_budget < 2
        || lattice.candidates.len() != lattice.block_size || lattice.transitions.len() != lattice.block_size
    {
        return None;
    }
    for (ids, rows) in lattice.candidates.iter().zip(&lattice.transitions).skip(1) {
        if ids.len() != k || rows.len() != row_width || rows.iter().any(|x| !x.is_finite())
            || ids.iter().enumerate().any(|(i, id)| ids[..i].contains(id))
        {
            return None;
        }
    }

    let mut frontier = BinaryHeap::new();
    let mut siblings = Vec::with_capacity(node_budget);
    let mut tree = Vec::with_capacity(node_budget);
    tree.push(DraftTreeNode {
        node_idx: 0,
        parent_idx: None,
        token_id: anchor,
        depth: 0,
        draft_prob: 1.0,
        sibling_dist: Vec::new(),
        children: Vec::new(),
    });
    siblings.push(expand(lattice, &mut frontier, 0, 1, 0, 0.0));

    // A child cannot outrank its parent on path probability. Thus the
    // frontier maximum is also the maximum over every unselected path.
    while tree.len() < node_budget {
        let edge = frontier.pop()?;
        let index = tree.len();
        tree[edge.parent].children.push(index);
        tree.push(DraftTreeNode {
            node_idx: index,
            parent_idx: Some(edge.parent),
            token_id: edge.token,
            depth: edge.depth,
            draft_prob: edge.conditional_prob,
            sibling_dist: siblings[edge.parent].clone(),
            children: Vec::new(),
        });
        if tree.len() < node_budget {
            siblings.push(expand(
                lattice, &mut frontier, index, edge.depth + 1, edge.rank, edge.path_log_prob,
            ));
        }
    }
    Some(tree)
}

fn expand(
    lattice: &SelectorLattice,
    frontier: &mut BinaryHeap<Edge>,
    parent: usize,
    depth: usize,
    predecessor_rank: usize,
    parent_log_prob: f64,
) -> Vec<(u32, f32)> {
    if depth == lattice.block_size {
        return Vec::new();
    }
    let k = lattice.top_k;
    let scores = &lattice.transitions[depth][predecessor_rank * k..(predecessor_rank + 1) * k];
    let max = f64::from(scores.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let denominator: f64 = scores.iter().map(|&score| (f64::from(score) - max).exp()).sum();
    let log_denominator = denominator.ln();
    let mut siblings = Vec::with_capacity(k);
    for (rank, (&score, &token)) in scores.iter().zip(&lattice.candidates[depth]).enumerate() {
        let conditional_log_prob = (f64::from(score) - max) - log_denominator;
        let conditional_prob = conditional_log_prob.exp() as f32;
        frontier.push(Edge {
            path_log_prob: parent_log_prob + conditional_log_prob,
            conditional_prob,
            parent,
            depth,
            rank,
            token,
        });
        siblings.push((token, conditional_prob));
    }
    siblings.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    siblings
}
