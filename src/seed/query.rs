//! THE RADIANT (`0.1.0` — Prime Radiant) — Seed: Precision Lexicon Query, Attribution & Cascade Tracer
//!
//! - Pure integer arithmetic (`Q1.14` / `i64` / `i128` + symmetric rounding, zero floats).
//! - Matrix Orientation Law: `hawkes_base_q14[dst][src]` everywhere.
//! - Zero-alloc `[u8; 64]` stack-buffer ASCII inflection fallback (`lookup_token_fuzzy`).
//! - Mass-conserving causal root attribution: inactive axes remain strictly `0`.

use std::collections::{HashMap, HashSet};

use crate::math::fixed::{Q14_ONE, Q14_ONE_I16, Q14_ONE_I64, round_shift14_i64};
use crate::math::spinor::fnv1a_64;
use crate::ontology::mechanisms::NUM_CANONICAL_VARS;
use crate::ontology::taxonomy::{
    FieldId, FieldProjection, NUM_FIELDS, matched_compound_phrases, normalize_folded,
    strip_phrase_boundary, tokenize_salient,
};

use super::{CausalHop, LexiconEntry, Posting, RadiantSeed};

const MIN_CASCADE_WEIGHT_Q14: i16 = 1_024;
const CASCADE_BEAM_WIDTH: usize = 8;
const MAX_PAIR_ATTRIB_Q14: i64 = 6_554; // 40% cap per causal root pair

/// Table-driven ASCII inflection/derivation fallback: `(suffix, min_len, replacements)`.
const SUFFIX_RULES: &[(&[u8], usize, &[&[u8]])] = &[
    (b"ies", 5, &[b"y"]),
    (b"ses", 5, &[b"sis"]),
    (b"es", 5, &[b""]),
    (b"ied", 5, &[b"y"]),
    (b"ed", 5, &[b"", b"e", b"ion", b"ment", b"ement"]),
    (b"ing", 5, &[b"", b"e", b"ion", b"ment", b"ement"]),
    (b"izations", 10, &[b""]),
    (b"ization", 9, &[b""]),
    (b"isations", 10, &[b""]),
    (b"isation", 9, &[b""]),
    (b"ation", 7, &[b"", b"e", b"ate"]),
    (b"ary", 7, &[b"", b"e", b"ion"]),
    (b"ory", 7, &[b"", b"e", b"ion"]),
    (b"ment", 7, &[b""]),
    (b"ists", 6, &[b"", b"ism"]),
    (b"ist", 6, &[b"", b"ism"]),
    (b"ers", 6, &[b"", b"e"]),
    (b"ors", 6, &[b"", b"e"]),
    (b"er", 6, &[b"", b"e"]),
    (b"or", 6, &[b"", b"e"]),
    (b"ic", 6, &[b"", b"e", b"y"]),
    (b"ive", 6, &[b"", b"e", b"ion"]),
    (b"al", 6, &[b"", b"e"]),
    (b"ly", 6, &[b""]),
];

impl RadiantSeed {
    /// Exact `O(log N)` lookup by precomputed FNV-1a 64-bit token hash.
    #[inline]
    pub fn lookup_token_hash(&self, token_hash: u64) -> Option<&LexiconEntry> {
        self.lexicon
            .binary_search_by_key(&token_hash, |e| e.token_hash)
            .ok()
            .and_then(|idx| self.lexicon.get(idx))
    }

    /// Exact `O(log N)` token lookup against the sorted precision-gated lexicon.
    #[inline]
    pub fn lookup_token(&self, token: &str) -> Option<&LexiconEntry> {
        if token.is_empty() {
            return None;
        }
        self.lookup_token_hash(fnv1a_64(token.as_bytes()))
    }

    /// Postings slice owned by a [`LexiconEntry`], bounds-checked against `self.postings`.
    #[inline]
    pub fn entry_postings(&self, entry: &LexiconEntry) -> &[Posting] {
        let start = entry.post_start as usize;
        let end = start.saturating_add(entry.post_count as usize);
        if end <= self.postings.len() {
            &self.postings[start..end]
        } else {
            &[]
        }
    }

    #[inline]
    fn lookup_joined(&self, stem: &[u8], suffix: &[u8]) -> Option<&LexiconEntry> {
        let total = stem.len() + suffix.len();
        if total < 3 || total > 64 {
            return None;
        }
        let mut buf = [0u8; 64];
        buf[..stem.len()].copy_from_slice(stem);
        buf[stem.len()..total].copy_from_slice(suffix);
        self.lookup_token_hash(fnv1a_64(&buf[..total]))
    }

    #[inline]
    fn lookup_stem_suffix_or_plural(&self, stem: &[u8], suffix: &[u8]) -> Option<&LexiconEntry> {
        let base_len = stem.len() + suffix.len();
        if base_len < 3 || base_len > 63 {
            return None;
        }
        let mut buf = [0u8; 64];
        buf[..stem.len()].copy_from_slice(stem);
        buf[stem.len()..base_len].copy_from_slice(suffix);
        if let Some(e) = self.lookup_token_hash(fnv1a_64(&buf[..base_len])) {
            return Some(e);
        }
        if base_len >= 4 {
            buf[base_len] = b's';
            return self.lookup_token_hash(fnv1a_64(&buf[..base_len + 1]));
        }
        None
    }

    /// Exact lookup with zero-allocation stack-buffer ASCII case & inflection fallback.
    ///
    /// Guards short anchors (`len < 4`) so `"aid"` never maps to `"aids"` and `"gas"` never strips `"s"`.
    pub fn lookup_token_fuzzy(&self, token: &str) -> Option<&LexiconEntry> {
        if token.is_empty() {
            return None;
        }
        if let Some(e) = self.lookup_token(token) {
            return Some(e);
        }
        let bytes = token.as_bytes();
        let n = bytes.len();
        if !token.is_ascii() || n > 56 {
            return None;
        }

        let mut low = [0u8; 64];
        let mut changed = false;
        for i in 0..n {
            let b = bytes[i].to_ascii_lowercase();
            if b != bytes[i] {
                changed = true;
            }
            low[i] = b;
        }
        let s = &low[..n];
        if changed {
            if let Some(e) = self.lookup_token_hash(fnv1a_64(s)) {
                return Some(e);
            }
        }
        if n < 4 {
            return None;
        }

        // 1. Bare plural / 3rd-person `-s` (skip `-ss` only; `n < 4` guards `gas`/`aid`).
        if s.ends_with(b"s") && !s.ends_with(b"ss") {
            let st = &s[..n - 1];
            if let Some(e) = self.lookup_stem_suffix_or_plural(st, b"") {
                return Some(e);
            }
            if st.len() >= 5 {
                if let Some(e) = self.lookup_joined(st, b"ment") {
                    return Some(e);
                }
            }
        }

        // 2. Table-driven suffix & derivational rules.
        for &(suf, min_len, reps) in SUFFIX_RULES {
            if n >= min_len && s.ends_with(suf) {
                let st = &s[..n - suf.len()];
                for &rep in reps {
                    if let Some(e) = self.lookup_stem_suffix_or_plural(st, rep) {
                        return Some(e);
                    }
                }
                if (suf == b"ed" || suf == b"ing")
                    && st.len() >= 4
                    && st[st.len() - 1] == st[st.len() - 2]
                {
                    if let Some(e) = self.lookup_stem_suffix_or_plural(&st[..st.len() - 1], b"") {
                        return Some(e);
                    }
                }
            }
        }

        // 3. Singular -> plural / canonical nominalization (`n >= 4`).
        if let Some(e) = self
            .lookup_joined(s, b"s")
            .or_else(|| self.lookup_joined(s, b"es"))
        {
            return Some(e);
        }
        if s.ends_with(b"y") {
            if let Some(e) = self.lookup_joined(&s[..n - 1], b"ies") {
                return Some(e);
            }
        }
        if s.ends_with(b"e") {
            let st = &s[..n - 1];
            return self
                .lookup_joined(st, b"ion")
                .or_else(|| self.lookup_joined(st, b"ing"))
                .or_else(|| self.lookup_joined(s, b"ment"));
        }
        self.lookup_joined(s, b"ion")
            .or_else(|| self.lookup_joined(s, b"ation"))
            .or_else(|| self.lookup_joined(s, b"ment"))
            .or_else(|| self.lookup_joined(s, b"ship"))
            .or_else(|| self.lookup_joined(s, b"al"))
    }

    fn score_lexicon_text(
        &self,
        text: &str,
    ) -> ([i64; NUM_FIELDS], [i64; NUM_CANONICAL_VARS], u32) {
        let mut axis_scores = [0i64; NUM_FIELDS];
        let mut node_scores = [0i64; NUM_CANONICAL_VARS];
        let mut hits = 0u32;

        // If multi-word compound phrases match, build per-axis allowed token sets with
        // compounds from *other* axes stripped so subsumed unigrams cannot hijack them.
        let compounds = matched_compound_phrases(text);
        let mut axis_allowed: [Option<HashSet<String>>; NUM_FIELDS] = Default::default();
        if !compounds.is_empty() {
            let folded = normalize_folded(text);
            for f in FieldId::ALL {
                if compounds.iter().any(|&(cf, _)| cf != f) {
                    let mut masked = folded.clone();
                    for &(cf, cphrase) in &compounds {
                        if cf != f {
                            masked = strip_phrase_boundary(&masked, cphrase);
                        }
                    }
                    axis_allowed[f.index()] = Some(tokenize_salient(&masked).into_iter().collect());
                }
            }
        }

        for tok in tokenize_salient(text) {
            let Some(entry) = self.lookup_token_fuzzy(&tok) else {
                continue;
            };
            let idf = entry.idf_q8 as i64;
            for post in self.entry_postings(entry) {
                let vid = post.var_id as usize;
                if vid >= self.nodes.len() || post.weight_q14 <= 0 {
                    continue;
                }
                let primary = self.nodes[vid].primary.index();
                if let Some(allowed) = &axis_allowed[primary] {
                    if !allowed.contains(&tok) {
                        continue;
                    }
                }
                let contrib = ((post.weight_q14 as i64) * idf) >> 8;
                if contrib <= 0 {
                    continue;
                }
                axis_scores[primary] += contrib;
                if vid < NUM_CANONICAL_VARS {
                    node_scores[vid] += contrib;
                }
                hits = hits.saturating_add(1);
            }
        }
        (axis_scores, node_scores, hits)
    }

    /// Returns ranked canonical mechanism nodes activated by `text`, normalized to `Q1.14`.
    pub fn activate_nodes(&self, text: &str) -> Vec<(u16, i16)> {
        let (_axis_scores, node_scores, hits) = self.score_lexicon_text(text);
        if hits == 0 {
            return Vec::new();
        }
        let max_score = node_scores.iter().copied().max().unwrap_or(0);
        if max_score <= 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for (vid, &sc) in node_scores.iter().enumerate() {
            if sc > 0 && vid < self.nodes.len() {
                let norm = (((sc as i128) * (Q14_ONE_I64 as i128) + (max_score as i128 / 2))
                    / (max_score as i128))
                    .clamp(1, Q14_ONE_I64 as i128) as i16;
                out.push((vid as u16, norm));
            }
        }
        out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }

    /// Projects text onto the 8 invariant civilizational phase axes (`Delta^7`).
    ///
    /// Uses unified `tokenize_salient` + primary-pure precision lexicon + dual-probe
    /// `FieldProjection::prior_from_text` + mass-conserving `[dst][src]` Hawkes & Layer-2
    /// causal root attribution (uniform fallback on zero signal).
    pub fn project_text(&self, text: &str) -> FieldProjection {
        let (lex_scores, node_scores, lex_hits) = self.score_lexicon_text(text);

        let p_geo = FieldProjection::prior_from_text(text, FieldId::GeopoliticsStatecraft);
        let p_inf = FieldProjection::prior_from_text(text, FieldId::InfoNarrativeLegitimacy);
        let prior_matched = p_geo == p_inf;

        if lex_hits == 0 && !prior_matched {
            return FieldProjection::uniform();
        }

        let mut direct = lex_scores;
        if prior_matched {
            for f in 0..NUM_FIELDS {
                let pw = p_geo.weights_q14[f].max(0) as i64;
                if pw > 0 {
                    direct[f] += pw * 2;
                }
            }
        }

        let adjusted = self.attribute_causal_roots(&direct, &node_scores);
        let max_v = adjusted.iter().copied().max().unwrap_or(0);
        if max_v <= 0 {
            return FieldProjection::uniform();
        }
        let mut shift = 0u32;
        while (max_v >> shift) > (1i64 << 16) {
            shift += 1;
        }
        let mut raw_i32 = [0i32; NUM_FIELDS];
        let mut best_axis = FieldId::GeopoliticsStatecraft;
        let mut best_val = -1i64;
        for f in 0..NUM_FIELDS {
            if adjusted[f] > 0 {
                raw_i32[f] = ((adjusted[f] >> shift) as i32).max(1);
                if adjusted[f] > best_val {
                    best_val = adjusted[f];
                    best_axis = FieldId::from_u8(f as u8);
                }
            }
        }
        FieldProjection::from_raw_weights(raw_i32, best_axis)
    }

    fn attribute_causal_roots(
        &self,
        direct: &[i64; NUM_FIELDS],
        node_scores: &[i64; NUM_CANONICAL_VARS],
    ) -> [i64; NUM_FIELDS] {
        let active_count = direct.iter().filter(|&&v| v > 0).count();
        if active_count <= 1 {
            return *direct;
        }

        let mut edge_link = [[0i64; NUM_FIELDS]; NUM_FIELDS];
        let limit = self.nodes.len().min(NUM_CANONICAL_VARS);
        for (u, &u_score) in node_scores.iter().enumerate().take(limit) {
            if u_score <= 0 {
                continue;
            }
            let src = self.nodes[u].primary.index();
            if direct[src] <= 0 {
                continue;
            }
            for e in self.node_edges(u) {
                let v = e.dst as usize;
                if v >= self.nodes.len() || e.weight_q14 <= 0 {
                    continue;
                }
                let dst = self.nodes[v].primary.index();
                if dst == src || direct[dst] <= 0 {
                    continue;
                }
                let ew = e.weight_q14 as i64;
                let add = if v < NUM_CANONICAL_VARS && node_scores[v] > 0 {
                    ew
                } else {
                    ew >> 1
                };
                edge_link[dst][src] = (edge_link[dst][src] + add).min(Q14_ONE_I64);
            }
        }

        let mut outflow = [[0i64; NUM_FIELDS]; NUM_FIELDS];
        for dst in 0..NUM_FIELDS {
            if direct[dst] <= 0 {
                continue;
            }
            let mut total_out = 0i64;
            for src in 0..NUM_FIELDS {
                if src == dst || direct[src] <= 0 {
                    continue;
                }
                let h_fwd = self.genome.hawkes_base_q14[dst][src].max(0) as i64;
                let h_rev = self.genome.hawkes_base_q14[src][dst].max(0) as i64;
                let drive_fwd = (h_fwd * 4).min(Q14_ONE_I64) + edge_link[dst][src];
                let drive_rev = (h_rev * 4).min(Q14_ONE_I64) + edge_link[src][dst];
                if drive_fwd > drive_rev {
                    let net = drive_fwd - drive_rev;
                    let frac_q14 = (net >> 1).min(MAX_PAIR_ATTRIB_Q14);
                    let base = direct[dst].min(direct[src].saturating_mul(2));
                    let amt = (((base as i128) * (frac_q14 as i128) + (Q14_ONE_I64 as i128 / 2))
                        >> 14) as i64;
                    if amt > 0 {
                        outflow[dst][src] = amt;
                        total_out += amt;
                    }
                }
            }
            let cap = direct[dst] >> 1;
            if total_out > cap && total_out > 0 {
                for src in 0..NUM_FIELDS {
                    if outflow[dst][src] > 0 {
                        outflow[dst][src] = (((outflow[dst][src] as i128) * (cap as i128))
                            / (total_out as i128))
                            as i64;
                    }
                }
            }
        }

        let mut adjusted = *direct;
        for dst in 0..NUM_FIELDS {
            for src in 0..NUM_FIELDS {
                let amt = outflow[dst][src];
                if amt > 0 {
                    adjusted[dst] -= amt;
                    adjusted[src] += amt;
                }
            }
        }
        adjusted
    }

    /// Multi-hop mechanistic cascade tracer over Layer-2 `edges` starting from `(var_id, strength_q14)`.
    pub fn trace_causal_cascade_from_nodes(
        &self,
        seeds: &[(u16, i16)],
        max_hops: usize,
        max_results: usize,
    ) -> Vec<CausalHop> {
        if seeds.is_empty() || max_hops == 0 || max_results == 0 || self.nodes.is_empty() {
            return Vec::new();
        }
        let mut best_strength = vec![0i16; self.nodes.len()];
        for &(vid, w) in seeds {
            let idx = vid as usize;
            if idx < self.nodes.len() && w > best_strength[idx] {
                best_strength[idx] = w.min(Q14_ONE_I16);
            }
        }
        let mut frontier: Vec<(u16, i16)> = best_strength
            .iter()
            .enumerate()
            .filter(|&(_, &w)| w > 0)
            .map(|(i, &w)| (i as u16, w))
            .collect();
        frontier.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        frontier.truncate(CASCADE_BEAM_WIDTH);

        let mut hop_map: HashMap<(u16, u16), CausalHop> = HashMap::new();
        for _ in 0..max_hops {
            if frontier.is_empty() {
                break;
            }
            let mut next_candidates: HashMap<u16, i16> = HashMap::new();
            for &(src_id, cur_strength) in &frontier {
                for e in self.node_edges(src_id as usize) {
                    let dst_id = e.dst;
                    if dst_id == src_id || (dst_id as usize) >= self.nodes.len() {
                        continue;
                    }
                    let eff_w =
                        round_shift14_i64((cur_strength as i64) * (e.weight_q14.max(0) as i64))
                            .clamp(0, Q14_ONE) as i16;
                    if eff_w < MIN_CASCADE_WEIGHT_Q14 {
                        continue;
                    }
                    let key = (src_id, dst_id);
                    let replace = match hop_map.get(&key) {
                        None => true,
                        Some(prev) => eff_w > prev.weight_q14,
                    };
                    if replace {
                        hop_map.insert(
                            key,
                            CausalHop {
                                src_id,
                                dst_id,
                                src_title: self
                                    .node_title(src_id as usize)
                                    .unwrap_or("")
                                    .to_string(),
                                dst_title: self
                                    .node_title(dst_id as usize)
                                    .unwrap_or("")
                                    .to_string(),
                                polarity: e.polarity,
                                lag_bucket: e.lag_bucket,
                                phase_q12: e.phase_q12,
                                weight_q14: eff_w,
                                evidence: self
                                    .str_slice(e.evidence_off, e.evidence_len)
                                    .to_string(),
                            },
                        );
                    }
                    if eff_w > best_strength[dst_id as usize] {
                        best_strength[dst_id as usize] = eff_w;
                        let entry = next_candidates.entry(dst_id).or_insert(0);
                        if eff_w > *entry {
                            *entry = eff_w;
                        }
                    }
                }
            }
            let mut next_frontier: Vec<(u16, i16)> = next_candidates.into_iter().collect();
            next_frontier.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            next_frontier.truncate(CASCADE_BEAM_WIDTH);
            frontier = next_frontier;
        }

        let mut hops: Vec<CausalHop> = hop_map.into_values().collect();
        hops.sort_by(|a, b| {
            b.weight_q14
                .cmp(&a.weight_q14)
                .then_with(|| a.lag_bucket.cmp(&b.lag_bucket))
                .then_with(|| a.src_id.cmp(&b.src_id))
                .then_with(|| a.dst_id.cmp(&b.dst_id))
        });
        hops.truncate(max_results);
        hops
    }

    /// Traces downstream Layer-2 cascades seeded from non-damper canonical nodes of `field`.
    pub fn trace_causal_cascade_from_field(
        &self,
        field: FieldId,
        max_hops: usize,
        max_results: usize,
    ) -> Vec<CausalHop> {
        let seeds: Vec<(u16, i16)> = self
            .nodes
            .iter()
            .filter(|n| n.primary == field && !n.is_damper)
            .map(|n| (n.id, Q14_ONE_I16))
            .collect();
        self.trace_causal_cascade_from_nodes(&seeds, max_hops, max_results)
    }

    /// Traces downstream Layer-2 cascades triggered by `text` (empty on zero-signal text).
    pub fn trace_causal_cascade(
        &self,
        text: &str,
        max_hops: usize,
        max_results: usize,
    ) -> Vec<CausalHop> {
        let mut seeds = self.activate_nodes(text);
        if seeds.is_empty() {
            let p_geo = FieldProjection::prior_from_text(text, FieldId::GeopoliticsStatecraft);
            let p_inf = FieldProjection::prior_from_text(text, FieldId::InfoNarrativeLegitimacy);
            if p_geo == p_inf {
                let primary = p_geo.primary_field();
                let pw = p_geo.weight_q14(primary).max(1);
                seeds = self
                    .nodes
                    .iter()
                    .filter(|n| n.primary == primary && !n.is_damper)
                    .map(|n| (n.id, pw))
                    .collect();
            } else {
                return Vec::new();
            }
        }
        self.trace_causal_cascade_from_nodes(&seeds, max_hops, max_results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ontology::mechanisms::CANONICAL_VARS;

    #[test]
    fn test_lookup_exact_and_fuzzy_inflections() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_700_000_000);
        let mut verified_exact = 0usize;
        let mut verified_fuzzy = 0usize;
        for spec in CANONICAL_VARS {
            for kw in spec.keywords.split_whitespace() {
                let entry = seed.lookup_token(kw).expect("canonical keyword indexed");
                assert!(!seed.entry_postings(entry).is_empty());
                verified_exact += 1;
                if kw.is_ascii() && kw.len() >= 5 && !kw.ends_with('s') {
                    let fu = seed
                        .lookup_token_fuzzy(&kw.to_ascii_uppercase())
                        .expect("case fold");
                    assert_eq!(fu.token_hash, entry.token_hash);
                    let plural = if kw.ends_with('y') {
                        format!("{}ies", &kw[..kw.len() - 1])
                    } else {
                        format!("{kw}s")
                    };
                    assert!(seed.lookup_token_fuzzy(&plural).is_some());
                    verified_fuzzy += 1;
                }
            }
        }
        assert!(verified_exact >= 300 && verified_fuzzy >= 100);
        assert!(seed.lookup_token_fuzzy("War").is_some());
        assert!(seed.lookup_token_fuzzy("wars").is_some());
        assert!(seed.lookup_token_fuzzy("").is_none());
        assert!(seed.lookup_token_fuzzy("zxqvplmrk").is_none());
        if let Some(aid_entry) = seed.lookup_token_fuzzy("aid") {
            for p in seed.entry_postings(aid_entry) {
                assert_ne!(
                    seed.nodes[p.var_id as usize].primary,
                    FieldId::DemographicsBioHealth
                );
            }
        }
    }

    #[test]
    fn test_project_text_zero_signal_returns_uniform() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_700_000_000);
        for q in ["", "   ", "?!.,;:", "zxqv plmrk blorp quux"] {
            let p = seed.project_text(q);
            assert_eq!(p, FieldProjection::uniform(), "failed on {q:?}");
            assert_eq!(p.sum_q14(), Q14_ONE);
        }
    }

    #[test]
    fn test_causal_root_attribution_yemen_and_sudan_zero_geo_leak() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_700_000_000);
        let yemen = seed.project_text("Yemen war blocks food and medicine");
        assert_eq!(yemen.sum_q14(), Q14_ONE);
        assert_eq!(
            yemen.primary_field(),
            FieldId::ConflictCorridors,
            "got {:?}",
            yemen.weights_q14
        );
        assert_eq!(
            yemen.weight_q14(FieldId::GeopoliticsStatecraft),
            0,
            "GEO leaked: {:?}",
            yemen.weights_q14
        );

        let sudan = seed.project_text("Sudan civil war displaces millions and halts grain harvest");
        assert_eq!(sudan.sum_q14(), Q14_ONE);
        assert_eq!(
            sudan.primary_field(),
            FieldId::ConflictCorridors,
            "got {:?}",
            sudan.weights_q14
        );
        assert_eq!(sudan.weight_q14(FieldId::GeopoliticsStatecraft), 0);

        let sudan_no_bio = seed.project_text("Sudan civil war halts grain harvest");
        assert_eq!(sudan_no_bio.sum_q14(), Q14_ONE);
        assert_eq!(
            sudan_no_bio.primary_field(),
            FieldId::ConflictCorridors,
            "got {:?}",
            sudan_no_bio.weights_q14
        );
        assert_eq!(sudan_no_bio.weight_q14(FieldId::GeopoliticsStatecraft), 0);

        // Inverse guardrail: 3 ECO cues vs 1 GEO cue must stay ECO (no root hijacking).
        let eco_guard = seed.project_text(
            "Global recession hits bank liquidity, sovereign bond yields, and diplomatic talks",
        );
        assert_eq!(eco_guard.sum_q14(), Q14_ONE);
        assert_eq!(
            eco_guard.primary_field(),
            FieldId::EconomyMonetary,
            "inverse guardrail failed: {:?}",
            eco_guard.weights_q14
        );
    }

    #[test]
    fn test_project_text_all_eight_axes_and_overflow_safety() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_700_000_000);
        let cases = [
            (
                "Bilateral treaty talks collapse after diplomatic sanctions and ambassador expulsion",
                FieldId::GeopoliticsStatecraft,
            ),
            (
                "PBOC and RBI adjust interest rates as sovereign bond yields and inflation climb",
                FieldId::EconomyMonetary,
            ),
            (
                "Grid blackout hits industrial refineries after LNG and crude oil pipeline outage",
                FieldId::EnergyMaterials,
            ),
            (
                "Severe drought and heatwave slash wheat harvest and deplete river irrigation",
                FieldId::ClimateWaterFood,
            ),
            (
                "Frontier AI compute cluster faces EUV lithography bottleneck in GPU production",
                FieldId::AiSpace,
            ),
            (
                "ISRO and CNSA reusable orbital rocket launches cut satellite payload cost to LEO",
                FieldId::AiSpace,
            ),
            (
                "WHO warns novel respiratory epidemic strains hospital ICU and vaccine supply",
                FieldId::DemographicsBioHealth,
            ),
            (
                "Artillery barrage and naval blockade halt commercial shipping through narrow strait",
                FieldId::ConflictCorridors,
            ),
            (
                "Deepfake disinformation campaign and state censorship spark election trust crisis",
                FieldId::InfoNarrativeLegitimacy,
            ),
        ];
        for (headline, expected) in cases {
            let p = seed.project_text(headline);
            assert_eq!(p.sum_q14(), Q14_ONE);
            assert_eq!(
                p.primary_field(),
                expected,
                "{headline:?} -> {:?} ({:?})",
                p.primary_field(),
                p.weights_q14
            );
        }
        let huge = "severe drought wheat harvest irrigation ".repeat(500);
        let p_huge = seed.project_text(&huge);
        assert_eq!(p_huge.sum_q14(), Q14_ONE);
        assert_eq!(p_huge.primary_field(), FieldId::ClimateWaterFood);
    }

    #[test]
    fn test_trace_causal_cascade_multihop_and_boundaries() {
        let seed = RadiantSeed::from_canonical_mechanisms(1_700_000_000);
        assert!(
            seed.trace_causal_cascade("zxqv plmrk blorp", 2, 10)
                .is_empty()
        );
        assert!(seed.trace_causal_cascade("war", 0, 10).is_empty());
        assert!(seed.trace_causal_cascade("war", 2, 0).is_empty());

        let hops = seed.trace_causal_cascade("Yemen war blocks food and medicine", 2, 12);
        assert!(!hops.is_empty() && hops.len() <= 12);
        let mut seen = std::collections::HashSet::new();
        for w in hops.windows(2) {
            assert!(w[0].weight_q14 >= w[1].weight_q14);
        }
        for h in &hops {
            assert!((h.src_id as usize) < seed.nodes.len());
            assert!((h.dst_id as usize) < seed.nodes.len());
            assert_ne!(h.src_id, h.dst_id);
            assert!(h.weight_q14 >= MIN_CASCADE_WEIGHT_Q14);
            assert!(!h.src_title.is_empty() && !h.dst_title.is_empty() && !h.evidence.is_empty());
            assert!(seen.insert((h.src_id, h.dst_id)));
        }
        let ais_hops = seed.trace_causal_cascade_from_field(FieldId::AiSpace, 2, 10);
        assert!(!ais_hops.is_empty() && ais_hops.len() <= 10);
    }
}
