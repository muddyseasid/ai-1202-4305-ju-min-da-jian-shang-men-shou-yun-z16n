from functools import lru_cache
from .contracts import Hit, Retrieval, visible_listing
from .postings import Postings, backfill_lane, domain_lane, rank_fuse
from ..primitives import Problem, decode, stable


# 每单车辆核验预算：多路召回共用，触顶即截断，避免高峰时段一路深扫拖慢响应。
VERIFY_BUDGET = 12
# 各召回路径在融合前保留的名次上限；跨路预算由融合后的统一截断保证。
LANE_CAP = 64


@lru_cache(maxsize=12)
def _index(edition_stamp, corpus_stamp):
    return Postings(decode(corpus_stamp))


def collect(intent, listing, frame, live):
    indexed = []
    for identity, row in sorted(listing.rows.items()):
        signal = live.states.get(identity)
        if visible_listing(row, frame.actor, frame.at, signal):
            indexed.append(row)
    return indexed


def retrieve(intent, edition, frame, live):
    if intent.edition != edition.number or intent.stamp != edition.stamp or edition.number != live.edition:
        raise Problem('RETRIEVAL_VERSION_CHANGED', status=409)
    indexed = collect(intent, edition, frame, live)
    lanes = dict(lexical={}, anchor={}, domain={}, backfill={})
    results = []
    if indexed and intent.positive:
        index = _index(edition.stamp, stable(indexed))
        permitted = index.eligible(intent.excluded)
        lanes['lexical'] = index.lexical(intent.positive, permitted)
        lanes['anchor'] = index.secondary(intent.positive, permitted)
        recalled = lanes['lexical'].keys() | lanes['anchor'].keys()
        lanes['domain'] = domain_lane(index, intent, recalled)
        covered = recalled | lanes['domain'].keys()
        # 词语召回（含锚点与领域路径）已产生证据但凑不齐核验预算时，才启用补车池；
        # 没有任何正向文本证据的查询不得借补车池放行。
        if recalled and len(covered) < VERIFY_BUDGET:
            lanes['backfill'] = backfill_lane(index, intent, covered, permitted)
        # 多路召回共用每单核验预算：秩融合后统一截断，已在预算内核实的车次照常返回。
        fused = rank_fuse(lanes, LANE_CAP)
        ordered = sorted(fused.items(), key=lambda pair: (-pair[1][0], pair[0]))[:VERIFY_BUDGET]
        for name, (rating, paths) in ordered:
            match = index.matched(name, intent.positive)
            results.append(Hit(index.documents[name], rating, paths, match, edition.number))
    return Retrieval(edition.number, edition.stamp, tuple(results), len(indexed),
                     {name: len(scores) for name, scores in lanes.items()})
