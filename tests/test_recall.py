from dataclasses import replace

from bulkyround.collection_days.service import head
from bulkyround.stair_request.service import prepare
from bulkyround.service_radius.postings import rank_fuse
from bulkyround.service_radius.service import retrieve, VERIFY_BUDGET
from bulkyround.street_closures.contracts import LiveView, Signal
from bulkyround.lift_constraints.service import decide
from bulkyround.primitives import Problem, RequestFrame
from tests import Workspace


def synthetic_row(key, *, label, at, radius=9.0, kg=200.0, vol=900, platform=True,
                  crew=2, stairs=6, group='north', tags=('家具', '收运'), body=None,
                  revision=1):
    return {
        'audience': ['reader', 'reviewer'],
        'body': body if body is not None else label + ' 正文',
        'closes': at + 99999,
        'fields': {'crew': crew, 'platform': platform, 'radius_km': radius,
                   'remaining_kg': kg, 'remaining_l': vol, 'stairs': stairs,
                   'travel_min': 10, 'truck': 'truck-' + key},
        'group': group, 'key': key, 'label': label, 'market': 'depot',
        'opens': at - 3600, 'revision': revision, 'tags': list(tags),
    }


class TestRecall(Workspace):
    def search(self, *, state=None, at=None, query=None):
        with self.desk.store.transaction() as tx:
            current = head(tx)
        request = {**self.case['normal'], 'at': self.at if at is None else at}
        if query is not None:
            request['query'] = query
        frame = RequestFrame.read(request, self.reader)
        terms = prepare(frame, current)
        health = LiveView(current.number, 1, state or {})
        return retrieve(terms, current, frame, health)

    def install_rows(self, rows, batch='synthetic', expected=0, aliases=None):
        self.desk.stage({'batch': batch, 'rows': rows})
        return self.desk.release({'batch': batch, 'expected': expected,
                                  'aliases': self.case['aliases'] if aliases is None else aliases,
                                  'at': self.at})

    def retrieve_synthetic(self, rows=None, *, query='约 拉旧家具', state=None, request='probe-1',
                           install=True):
        if install:
            self.install_rows(rows)
        with self.desk.store.transaction() as tx:
            edition = head(tx)
        frame = RequestFrame.read({**self.case['normal'], 'query': query, 'request': request,
                                   'at': self.at, 'limit': 20}, self.reader)
        terms = prepare(frame, edition)
        live = LiveView(edition.number, 1, state or {})
        return retrieve(terms, edition, frame, live), frame, terms, live

    def test_rank_fusion_is_invariant_under_channel_scaling(self):
        # TRAP-50: unrelated scales must not swamp the other retrieval path.
        raw = {'lex':{'first':2,'second':1},'metadata':{'second':500,'first':2}}
        expected = rank_fuse(raw,20)
        scaled = {**raw,'metadata':{'second':500_000_000,'first':2_000_000}}
        self.assertEqual(rank_fuse(scaled,20),expected)
        self.assertAlmostEqual(expected['first'][0],1/29+1/30)
        self.assertEqual(expected['first'][1],('lex','metadata'))

    def test_all_masked_returns_empty(self):
        # TRAP-35: an empty authorized set cannot cause an invalid score or ranking.
        self.install_catalog()
        live={row['key']:Signal(blocked=True) for row in self.case['feed']['rows']}
        results = self.search(state=live)
        self.assertEqual(results.hits,())
        self.assertEqual(results.pool_size,0)
        self.assertEqual(sum(results.route_counts.values()),0)

    def test_protected_documents_absent_from_retrieval(self):
        self.install_catalog()
        candidates=self.search().hits
        self.assertIn('desk-a',{hit.row['key'] for hit in candidates})
        self.assertTrue(all(hit.row['key']!='restricted-proof' for hit in candidates))
        self.assertTrue(all(hit.edition==1 for hit in candidates))

    def test_expiry_is_half_open(self):
        # TRAP-23: the end boundary belongs to the following interval.
        self.install_catalog()
        row=self.case['feed']['rows'][0]
        self.assertIn('desk-a',{hit.row['key'] for hit in self.search(at=row['closes']-1).hits})
        self.assertNotIn('desk-a',{hit.row['key'] for hit in self.search(at=row['closes']).hits})

    def test_exclusion_applies_to_every_channel(self):
        self.install_catalog()
        term=self.case['feed']['rows'][0]['tags'][0]
        result=self.search(query=self.case['normal']['query']+' -'+term)
        self.assertEqual(result.hits,())

    def test_retrieval_is_version_bound(self):
        self.install_catalog()
        with self.desk.store.transaction() as tx:
            catalog=head(tx)
        frame=RequestFrame.read(self.case['normal'],self.reader)
        terms=replace(prepare(frame,catalog),stamp='outdated')
        with self.assertRaisesRegex(Problem,'RETRIEVAL_VERSION_CHANGED'):
            retrieve(terms,catalog,frame,LiveView(catalog.number,0,{}))

    def test_shared_verification_budget_truncates_deep_scan(self):
        # 多路召回共用每单核验预算：词面命中再多，融合后也只返回预算内的已核实车次。
        rows = [synthetic_row(f'lex-{index:02d}', label=f'旧家具收运车 {index}', at=self.at)
                for index in range(VERIFY_BUDGET + 2)]
        result, *_ = self.retrieve_synthetic(rows)
        keys = [hit.row['key'] for hit in result.hits]
        self.assertEqual(result.pool_size, VERIFY_BUDGET + 2)
        self.assertEqual(len(keys), VERIFY_BUDGET)
        self.assertEqual(len(set(keys)), VERIFY_BUDGET)
        self.assertEqual(result.route_counts['backfill'], 0)
        self.assertTrue(all(hit.edition == 1 for hit in result.hits))

    def test_backfill_admits_visible_trucks_without_textual_match(self):
        # 词语召回凑不齐时，词面未命中但半径、载重、容积、尾板达标的可见车次补进推荐。
        lexical = [synthetic_row(f'lex-{index:02d}', label=f'旧家具收运车 {index}', at=self.at)
                   for index in range(3)]
        silent = {**synthetic_row('silent-good', label='静音工程保障单元', at=self.at,
                                  tags=('备用',)),
                  'body': '与旧物描述无字面重合的备用运力。'}
        too_far = {**silent, 'key': 'silent-far', 'group': 'south',
                   'fields': {**silent['fields'], 'radius_km': 0.5}}
        overloaded = {**silent, 'key': 'silent-tight', 'group': 'south',
                      'fields': {**silent['fields'], 'remaining_kg': 10.0, 'remaining_l': 20}}
        no_platform = {**silent, 'key': 'silent-nolift', 'group': 'south',
                       'fields': {**silent['fields'], 'platform': False}}
        result, *_ = self.retrieve_synthetic(lexical + [silent, too_far, overloaded, no_platform])
        keys = {hit.row['key'] for hit in result.hits}
        self.assertIn('silent-good', keys)
        self.assertNotIn('silent-far', keys)
        self.assertNotIn('silent-tight', keys)
        self.assertNotIn('silent-nolift', keys)
        backfilled = [hit for hit in result.hits if 'backfill' in hit.routes]
        self.assertEqual([hit.row['key'] for hit in backfilled], ['silent-good'])
        self.assertEqual(backfilled[0].overlap, ())
        self.assertGreaterEqual(result.route_counts['backfill'], 1)

    def test_backfill_respects_exclusion_terms(self):
        silent = {**synthetic_row('silent-good', label='静音工程保障单元', at=self.at,
                                  tags=('备用',)),
                  'body': '与旧物描述无字面重合的备用运力。'}
        result, *_ = self.retrieve_synthetic([silent], query='约 拉旧家具 -备用')
        self.assertEqual(result.hits, ())
        self.assertEqual(result.route_counts['backfill'], 0)

    def test_blocked_truck_is_rejudged_out_of_backfill_pool(self):
        # 封车后补车池同步改判：被实时停用的车次既不在可见清单，也无法借补车池回流。
        lexical = [synthetic_row(f'lex-{index:02d}', label=f'旧家具收运车 {index}', at=self.at)
                   for index in range(3)]
        silent = {**synthetic_row('silent-good', label='静音工程保障单元', at=self.at,
                                  tags=('备用',)),
                  'body': '与旧物描述无字面重合的备用运力。'}
        rows = lexical + [silent]
        before, *_ = self.retrieve_synthetic(rows)
        self.assertIn('silent-good', {hit.row['key'] for hit in before.hits})
        blocked, *_ = self.retrieve_synthetic(state={'silent-good': Signal(blocked=True)},
                                              request='probe-blocked', install=False)
        self.assertNotIn('silent-good', {hit.row['key'] for hit in blocked.hits})
        self.assertEqual(blocked.route_counts['backfill'], 0)
        self.assertEqual(blocked.pool_size, before.pool_size - 1)

    def test_republished_truck_is_rejudged_in_backfill_pool(self):
        # 改版后补车池同步改判：新版载重不达标的车次不再补入。
        lexical = [synthetic_row(f'lex-{index:02d}', label=f'旧家具收运车 {index}', at=self.at)
                   for index in range(3)]
        silent = {**synthetic_row('silent-good', label='静音工程保障单元', at=self.at,
                                  tags=('备用',)),
                  'body': '与旧物描述无字面重合的备用运力。'}
        before, *_ = self.retrieve_synthetic(lexical + [silent])
        self.assertIn('silent-good', {hit.row['key'] for hit in before.hits})
        revised = {**silent, 'revision': 2,
                   'fields': {**silent['fields'], 'remaining_kg': 10.0, 'remaining_l': 20}}
        self.install_rows([revised], batch='correction', expected=1)
        with self.desk.store.transaction() as tx:
            edition = head(tx)
        frame = RequestFrame.read({**self.case['normal'], 'request': 'probe-revised',
                                   'at': self.at, 'limit': 20}, self.reader)
        terms = prepare(frame, edition)
        after = retrieve(terms, edition, frame, LiveView(edition.number, 1, {}))
        self.assertEqual(edition.number, 2)
        self.assertNotIn('silent-good', {hit.row['key'] for hit in after.hits})
        self.assertEqual(after.route_counts['backfill'], 0)

    def test_backfill_never_fires_without_positive_text_evidence(self):
        silent = {**synthetic_row('silent-good', label='静音工程保障单元', at=self.at,
                                  tags=('备用',)),
                  'body': '与旧物描述无字面重合的备用运力。'}
        result, *_ = self.retrieve_synthetic([silent], query='zxqvvpermuted', request='probe-foreign')
        self.assertEqual(result.hits, ())
        self.assertEqual(sum(result.route_counts.values()), 0)

    def test_backfilled_candidate_goes_through_business_adjudication(self):
        # 补入车次与词语召回车次走同一套业务裁决：楼层/搬运员不达标即被否决。
        weak = synthetic_row('silent-weak', label='静音保障单元乙', at=self.at, tags=('备用',),
                             platform=True, crew=1, stairs=0)
        weak = {**weak, 'body': '字面不命中但楼层运力薄弱的备用车。'}
        lexical = [synthetic_row(f'lex-{index:02d}', label=f'旧家具收运车 {index}', at=self.at)
                   for index in range(2)]
        retrieval, frame, terms, live = self.retrieve_synthetic(lexical + [weak])
        self.assertIn('silent-weak', {hit.row['key'] for hit in retrieval.hits})
        verdict = decide(retrieval, live, frame, terms)
        self.assertNotIn('silent-weak', {entry.hit.row['key'] for entry in verdict.allowed})
        reasons = {entry.hit.row['key']: entry.reason for entry in verdict.withheld}
        self.assertEqual(reasons['silent-weak'], 'STAIRS_REQUIRE_TWO_HANDLERS')
        self.assertEqual(len(verdict.allowed) + len(verdict.withheld), len(retrieval.hits))
