# Changelog

## [0.17.0](https://github.com/jolars/lazymatrix/compare/v0.16.2...v0.17.0) (2026-12-25)

### Breaking changes

- process buffered matrices in native block order ([`2f0316d`](https://github.com/jolars/lazymatrix/commit/2f0316d9bfe9ddd4720559b2b1a32038574d9d17))

### Features

- compute paired transpose products over a column range ([`a740d0c`](https://github.com/jolars/lazymatrix/commit/a740d0c32bb70d20ec0c41ead1a0e145e4daa8ee))
- stream buffered forward products in a single scan ([`7f3035b`](https://github.com/jolars/lazymatrix/commit/7f3035b574a23a6d717cab2177db219fb41323b5))
- borrow mapped columns through indexed row selections ([`72eb62d`](https://github.com/jolars/lazymatrix/commit/72eb62d2a96690e985e99392ac0053778a3df0f2))
- add optional read-only mappings for packed binary matrices ([`2baf601`](https://github.com/jolars/lazymatrix/commit/2baf601277b4a9476500213a76e06088db98a867))
- apply fitted normalization to a caller-supplied column ([`3c28e5e`](https://github.com/jolars/lazymatrix/commit/3c28e5e456a55715e13cd5bfa5a13d22d8f1bfe1))
- stream selected rows from block readers ([`191aa8c`](https://github.com/jolars/lazymatrix/commit/191aa8cbf111fa8d79e9770e9c758de649ffef3a))
- read packed integers exactly into double-precision blocks ([`d94892c`](https://github.com/jolars/lazymatrix/commit/d94892c2d6eea4baeccf4851ccd3be1e0b05e051))
- decode packed byte matrices through a lookup table ([`002539a`](https://github.com/jolars/lazymatrix/commit/002539a52df1cadd6cccc005101378965ac0cb5e))
- widen f32 blocks in place for f64 computation ([`f80871f`](https://github.com/jolars/lazymatrix/commit/f80871f1dfe45a57bc5a148718cc19893fe0843e))
- expose optional block access hints for packed files and Zarr ([`8b7432f`](https://github.com/jolars/lazymatrix/commit/8b7432ff2cdcfb822ba27d82b50722583a94f684))
- read packed binary matrices in bounded blocks ([`e755059`](https://github.com/jolars/lazymatrix/commit/e75505912d5dc00cc335bd7b25638d5166319dba))
- stream column statistics over buffered reads ([`c0b9672`](https://github.com/jolars/lazymatrix/commit/c0b967249f0e950724e90d84aeeaa07f586bc36b))
- add buffered matrix products over block readers ([`6da05ab`](https://github.com/jolars/lazymatrix/commit/6da05abd3cb4854c07b7e7684274e6fa7238d5d9))

### Bug Fixes

- preserve nonfinite sparse products and skip empty block visits ([`36bd655`](https://github.com/jolars/lazymatrix/commit/36bd655d2cccb7068de3d9b255c4081816997f20))
- preserve execution policy and numerical order in buffered products ([`ce25060`](https://github.com/jolars/lazymatrix/commit/ce25060127fb6a31e7a8820a62e508811242513f))
- restrict full Zarr scans to chunks inside the array bounds ([`0f6699a`](https://github.com/jolars/lazymatrix/commit/0f6699a261f089a689656d31327eb3663ccbaa1e))
- center buffered entries before summing products ([`3598fa4`](https://github.com/jolars/lazymatrix/commit/3598fa4a1c884448f8bb34935b58348a389807b1))

### Performance Improvements

- prefetch a following column during checked block updates ([`fdaacfd`](https://github.com/jolars/lazymatrix/commit/fdaacfd8db66814fe20f736c21a6c9d4529e3673))
- reuse supplied columns in paired transpose products ([`c6f8075`](https://github.com/jolars/lazymatrix/commit/c6f80753136a2e3f6989be09e60bc7f24a1ebd4b))
- locate sorted row spans with binary search ([`9d31c56`](https://github.com/jolars/lazymatrix/commit/9d31c56cab7278f0d2f0a1d3e804e56a69cc4275))
- use positioned reads for Unix binary matrices ([`7ffac0d`](https://github.com/jolars/lazymatrix/commit/7ffac0dc5befd92f52b7647d1f5509bd6ae68927))
- borrow indexed columns for paired transpose products ([`74acd80`](https://github.com/jolars/lazymatrix/commit/74acd804805f784f04fa0c6e522b9fd9e5c3d2b0))
- share buffered scans across two transpose products ([`ebfd926`](https://github.com/jolars/lazymatrix/commit/ebfd92600bac82f6464d7751b3ce3cee73ab04f7))
- apply buffered products directly to selected rows ([`0b0d527`](https://github.com/jolars/lazymatrix/commit/0b0d5279b0669a7a560544591ac1640a56d2cb1d))
- process buffered matrices in native block order ([`2f0316d`](https://github.com/jolars/lazymatrix/commit/2f0316d9bfe9ddd4720559b2b1a32038574d9d17))
- vectorize centered block products and streamline binary reads ([`51c490d`](https://github.com/jolars/lazymatrix/commit/51c490d7cbc6efe3f3bc6a106b6763ed4b7e3a61))

## [0.16.2](https://github.com/jolars/lazymatrix/compare/v0.16.1...v0.16.2) (2026-12-23)

### Performance Improvements

- reuse weighted panels in raw faer Gram products ([`1364468`](https://github.com/jolars/lazymatrix/commit/13644684526672268019bc6155b503c9028ffb8e))

## [0.16.1](https://github.com/jolars/lazymatrix/compare/v0.16.0...v0.16.1) (2026-12-22)

### Performance Improvements

- vectorize paired weighted reductions with AVX2 intrinsics ([`f5c94aa`](https://github.com/jolars/lazymatrix/commit/f5c94aaf60ab378fdc08b85092da551ede1d09bc))
- count finite outputs in AVX2 checked column updates ([`7d5689e`](https://github.com/jolars/lazymatrix/commit/7d5689ea1d82c8bace7328647a29b2b345d99164))
- dispatch dense fitting passes to AVX2 and stabilize constant column scans ([`96c1c74`](https://github.com/jolars/lazymatrix/commit/96c1c74a6b69c9aca24d0504a366b5fce88dd6f2))

## [0.16.0](https://github.com/jolars/lazymatrix/compare/v0.15.0...v0.16.0) (2026-12-21)

### Features

- configure runtime SIMD selection through `Execution` ([`f3fdace`](https://github.com/jolars/lazymatrix/commit/f3fdacebf6fd4e2bce063efbb10c9fff3bfcd54c))

### Bug Fixes

- restore parallel and portable SIMD builds ([`58402fe`](https://github.com/jolars/lazymatrix/commit/58402fe9299fc06fb4b354709d45de7c871b130e))

### Performance Improvements

- dispatch contiguous row and chain conversion to AVX2 ([`c4c8a0c`](https://github.com/jolars/lazymatrix/commit/c4c8a0c6b0b4a59d6db3afb9d57e4064b46f2a5b))
- streamline SIMD dispatch for borrowed column dots ([`c5cb6b7`](https://github.com/jolars/lazymatrix/commit/c5cb6b70ddc9fffe2e94a4303be8ef44dd1002b8))
- share dense row fitting and conversion across backends ([`a934209`](https://github.com/jolars/lazymatrix/commit/a9342096207ea63769b48aafd4e17d3024883126))
- vectorize contiguous row and chain conversion ([`6f99b03`](https://github.com/jolars/lazymatrix/commit/6f99b039f2ed12189ca0b7d0c8c6bf26a9590889))
- vectorize row-major ndarray column norms and extrema ([`bfceb38`](https://github.com/jolars/lazymatrix/commit/bfceb3886c1332bd354d5dd2abe26fe8a7c8bcec))
- tile mixed-chain column fitting for column-major locality ([`8fe7e1f`](https://github.com/jolars/lazymatrix/commit/8fe7e1fd7960d427d63054c8af4f82e2c78e8b1f))
- vectorize column fitting in mixed normalization chains ([`6e79461`](https://github.com/jolars/lazymatrix/commit/6e79461d856d111bd49ae3273ee1ed9bfc2a9a68))
- vectorize column-major row normalization fitting ([`f527abe`](https://github.com/jolars/lazymatrix/commit/f527abe57b5888958a6d58a6641336526e697721))
- vectorize row-major normalization fitting ([`d3d7842`](https://github.com/jolars/lazymatrix/commit/d3d7842efae0d4acde1663fe4110b04833bf91f1))
- vectorize weighted Gram panel accumulation ([`60bf2e6`](https://github.com/jolars/lazymatrix/commit/60bf2e60a609e1ece0f478f0b9b1bb81f75f023e))
- vectorize centered dense vector and batched products ([`f5ef9e3`](https://github.com/jolars/lazymatrix/commit/f5ef9e3c0e899407c9e8d0a0667fd4f0b9732fb0))
- tune SIMD dispatch and accelerate f32 kernels ([`55a96f0`](https://github.com/jolars/lazymatrix/commit/55a96f07700616ce27d874d897b1e2703805c8fe))
- vectorize centered and vector reductions ([`d3725ba`](https://github.com/jolars/lazymatrix/commit/d3725ba3d703870834c7eff858601e6fe073d6a7))
- vectorize dense updates and weighted column statistics ([`8eba998`](https://github.com/jolars/lazymatrix/commit/8eba99858cc4659291cd8bebf972ebd0cf78dbf2))
- vectorize centered and weighted column dots ([`8e4927b`](https://github.com/jolars/lazymatrix/commit/8e4927b80b6daaebeb12601546a149f5a2c447ef))
- vectorize dense column dots and checked updates ([`5fa48d9`](https://github.com/jolars/lazymatrix/commit/5fa48d91516bb736c7844aadad487a73381e0534))

## [0.15.0](https://github.com/jolars/lazymatrix/compare/v0.14.0...v0.15.0) (2026-12-17)

### Breaking changes

- select parallel column fitting automatically ([`c80cfbf`](https://github.com/jolars/lazymatrix/commit/c80cfbf5af1a51b611d0933e3aa59d779acb644b))

### Features

- select parallel column fitting automatically ([`c80cfbf`](https://github.com/jolars/lazymatrix/commit/c80cfbf5af1a51b611d0933e3aa59d779acb644b))
- configure parallelism per matrix ([`d3b0ce7`](https://github.com/jolars/lazymatrix/commit/d3b0ce79c5b773289728ad282820d850fa99f527))
- add indexed row selection to fitted column matrices ([`836489e`](https://github.com/jolars/lazymatrix/commit/836489efb591d3ad434d29e61aa7ba1cd1609bae))

### Bug Fixes

- recognize shared test feature gates in the core consumer ([`a847c0b`](https://github.com/jolars/lazymatrix/commit/a847c0bac65a6980065ba512cab2d6d53ad247bd))
- restore CI after parallel execution changes ([`ab908a1`](https://github.com/jolars/lazymatrix/commit/ab908a1ed954d7117700e77bf2900823ba0a5729))
- preserve serial execution in normalized batched products ([`ddde859`](https://github.com/jolars/lazymatrix/commit/ddde8599b2ecd82523c66fe9fb470ceb469c3892))

### Performance Improvements

- tune parallel dispatch using two-host measurements ([`72a7315`](https://github.com/jolars/lazymatrix/commit/72a73153e1364b283c05870a23f8845c974f50a1))
- overlap Zarr reads with chunk processing ([`6af2fc4`](https://github.com/jolars/lazymatrix/commit/6af2fc466516e5c8ce6ace8c101efa46516d5837))
- parallelize eager conversion into dense storage ([`c0e7a48`](https://github.com/jolars/lazymatrix/commit/c0e7a48f9f4807db1aff9cf6a39bcaf8e5575d01))
- parallelize row normalization and ordered chains ([`2186db7`](https://github.com/jolars/lazymatrix/commit/2186db74785463aea9b7d837a64bd4014a84c55a))
- parallelize CSR and indexed row column statistics ([`05a30ec`](https://github.com/jolars/lazymatrix/commit/05a30ecc7618923b4ad9209d9d2b12bc3c4c896e))
- parallelize row fitting and exact column quantiles ([`74f0755`](https://github.com/jolars/lazymatrix/commit/74f075573db15a7591d7310142fdb7b68a243418))
- extend parallel weighted Gram products ([`0146dfd`](https://github.com/jolars/lazymatrix/commit/0146dfd169d01d0230af8128cff98219f4793ca4))
- parallelize uncentered dense and sparse batches ([`6ae6ab5`](https://github.com/jolars/lazymatrix/commit/6ae6ab59c794c5f4aabd4eb9c118159547b08381))
- parallelize sparse scatter products ([`a75c8e8`](https://github.com/jolars/lazymatrix/commit/a75c8e82f6152fbb0a4407b8401ce16e6465edee))
- parallelize remaining dense vector layouts ([`b7ec5d0`](https://github.com/jolars/lazymatrix/commit/b7ec5d0c2decbb91b04ad8295422a8445d8c0ccf))
- parallelize borrowed view vector products ([`61823c1`](https://github.com/jolars/lazymatrix/commit/61823c129139d26e7c313caa99ff42290a8439fc))
- parallelize weighted column reductions ([`b4288b3`](https://github.com/jolars/lazymatrix/commit/b4288b3cb794b91d6b2a53c46e5d535ec1985d6a))
- parallelize centered dense batched products ([`c8ca421`](https://github.com/jolars/lazymatrix/commit/c8ca421f0756ac8ee7589cb7366405ffaa7f6776))
- parallelize CSR forward vector products ([`c1d70d6`](https://github.com/jolars/lazymatrix/commit/c1d70d6d87be4cbe94b89cbdf834474fb2d77be0))
- parallelize faer transpose vector products ([`08a365c`](https://github.com/jolars/lazymatrix/commit/08a365cb0983e50f13c1bdfcc969f727d6c57384))
- parallelize nalgebra transpose vector products ([`4db442c`](https://github.com/jolars/lazymatrix/commit/4db442ca3e9bafe8e3c1162c5d64913e1d26394a))
- parallelize ndarray and sprs vector products ([`6c11991`](https://github.com/jolars/lazymatrix/commit/6c1199134fa3aecead534629fd5004c049a626d8))
- parallelize weighted Gram across in-memory backends ([`50aa0f5`](https://github.com/jolars/lazymatrix/commit/50aa0f53d629a15597ea12c62ee4279c69c5173c))
- parallelize dense faer weighted Gram products ([`da55c02`](https://github.com/jolars/lazymatrix/commit/da55c021d8223aba219aed535dd3eaa5967f5d93))

## [0.14.0](https://github.com/jolars/lazymatrix/compare/v0.13.0...v0.14.0) (2026-12-14)

### Features

- add weighted products for indexed columns ([`93316de`](https://github.com/jolars/lazymatrix/commit/93316de9970115911a77c0c245d09ed733fb2036))

### Bug Fixes

- **deps:** patch vulnerable CSS selector dependency ([`2455d4b`](https://github.com/jolars/lazymatrix/commit/2455d4bd8fc2a1b9776453ac31c9865efd53eabe))

### Performance Improvements

- follow storage layout in uncentered dense products ([`f0a1213`](https://github.com/jolars/lazymatrix/commit/f0a121343df349a553a4d807cee95f3a08f92bb7))

## [0.13.0](https://github.com/jolars/lazymatrix/compare/v0.12.0...v0.13.0) (2026-12-13)

### Features

- add borrowed indexed column selections ([`688ba48`](https://github.com/jolars/lazymatrix/commit/688ba48a1a62924aeb1ff9be556f059fb5bf378c))
- fuse weighted column sums and squared norms ([`181ea70`](https://github.com/jolars/lazymatrix/commit/181ea70cff7e7673bd19ca704790cbeaebf7a453))
- add row-scaled operator products ([`d944577`](https://github.com/jolars/lazymatrix/commit/d94457745ab0eca7e0ef9d04befd80e791bf8638))
- fit column normalization with partial overrides ([`62fa54e`](https://github.com/jolars/lazymatrix/commit/62fa54e0185d6e3b422a8328923ef5fb685b3b2a))
- expose `LazyColumn::affine_parts` ([`4611124`](https://github.com/jolars/lazymatrix/commit/46111241065f154cf7a68940ddb3522c1e8cf96a)), fixes [#64](https://github.com/jolars/lazymatrix/issues/64)

### Bug Fixes

- preserve exact statistics for finite constant columns ([`58591c7`](https://github.com/jolars/lazymatrix/commit/58591c7c9f8b1209b4a66910bfd60534488e6549))
- center dense column operations before accumulation ([`9c470b3`](https://github.com/jolars/lazymatrix/commit/9c470b3c3ffc07fa5c861dd59aca0d583ff86b10))

## [0.12.0](https://github.com/jolars/lazymatrix/compare/v0.11.0...v0.12.0) (2026-11-11)

### Breaking changes

- support custom normalization recipes ([`fa9d877`](https://github.com/jolars/lazymatrix/commit/fa9d8778d761ee6ed61998c9f203cc88d20ab810))
- add calibrated quantile scaling ([`4662044`](https://github.com/jolars/lazymatrix/commit/4662044cf11db4e485baf6bbb704f6d3005b74a1))
- **python:** expose row normalization ([`499a402`](https://github.com/jolars/lazymatrix/commit/499a4024aa89058d02928287f7874d42fecda1f9))
- add borrowed row and chain columns ([`5c2baff`](https://github.com/jolars/lazymatrix/commit/5c2baff4266309c88e3a96346ca2f0804338bc5a))

### Features

- support custom normalization recipes ([`fa9d877`](https://github.com/jolars/lazymatrix/commit/fa9d8778d761ee6ed61998c9f203cc88d20ab810))
- add calibrated quantile scaling ([`4662044`](https://github.com/jolars/lazymatrix/commit/4662044cf11db4e485baf6bbb704f6d3005b74a1))
- **python:** add `normalize()` factory ([`bb86947`](https://github.com/jolars/lazymatrix/commit/bb869474f1afe8072ec116b17e824f7f83e1f78c))
- **python:** expose row normalization ([`499a402`](https://github.com/jolars/lazymatrix/commit/499a4024aa89058d02928287f7874d42fecda1f9))
- add eager row and chain conversion ([`7c524b8`](https://github.com/jolars/lazymatrix/commit/7c524b8862de9e98f26fb5a4dff28d75f6e8df5d))
- add weighted row and chain operations ([`8c25789`](https://github.com/jolars/lazymatrix/commit/8c25789ecf88ecbc6e5a909f0a341a794ff8008a))
- add borrowed row and chain columns ([`5c2baff`](https://github.com/jolars/lazymatrix/commit/5c2baff4266309c88e3a96346ca2f0804338bc5a))
- add borrowed row and chain normalization ([`367b508`](https://github.com/jolars/lazymatrix/commit/367b508057c8daea440949373ebceba7d38ef4c6))
- add batched row and chain products ([`a4e402f`](https://github.com/jolars/lazymatrix/commit/a4e402fff9b111b9ee7dd5c60a14f1355e33939c))

### Bug Fixes

- **ci:** pin pest for Rust 1.87 checks ([`4fd7582`](https://github.com/jolars/lazymatrix/commit/4fd7582cee98744b3e3ff79813273b3a2534a889))

## [0.11.0](https://github.com/jolars/lazymatrix/compare/v0.10.0...v0.11.0) (2026-11-06)

### Features

- add row and chain product workspace (#28) ([`4f3718a`](https://github.com/jolars/lazymatrix/commit/4f3718a06f5641a2ace49c2d7bd17bad4cb79080))
- add fused row and pipeline products ([`df88d1b`](https://github.com/jolars/lazymatrix/commit/df88d1b14b7bc250b62be355bf7b65b7d593a042))

### Performance Improvements

- vectorize contiguous ndarray column updates ([`94e7c1c`](https://github.com/jolars/lazymatrix/commit/94e7c1c941f3b8be8069ffbefb0b2597937196f7))
- reduce reversed columns in memory order ([`d551db8`](https://github.com/jolars/lazymatrix/commit/d551db8fe11dada374505e252fafffa58336b3d2))
- reuse contiguous kernels for vector reductions ([`fe41613`](https://github.com/jolars/lazymatrix/commit/fe416135c879b9112fb8a774a238978e3ae9937a))

## [0.10.0](https://github.com/jolars/lazymatrix/compare/v0.9.0...v0.10.0) (2026-11-04)

This version introduces row normalization for dense and sparse matrices, along
with ordered normalization recipes. To support both axes consistently, I have
reworked the API and taken the opportunity to simplify how matrices store and
expose fitted parameters. This brings several breaking changes to the Rust API:

- `Normalization`, `NormalizationParams`, and `NormalizationStats` are renamed
  `ColumnNormalization`, `ColumnNormalizationParams`, and
  `ColumnNormalizationStats`. The name `NormalizationParams` now denotes a trait
  shared by fitted column, row, and chain parameters.
- `LazyMatrix<M, F>` and `EagerMatrix<M, F>` now take a fitted parameter type as
  their second generic argument. For example, use
  `LazyMatrix<M, ColumnNormalizationParams<F>>` for column normalization or
  `LazyMatrix<M, RowNormalizationParams<F>>` for row normalization.
- `LazyMatrix::from_normalization(data, params)` becomes
  `LazyMatrix::from_parts(data, params)`. The old
  `from_parts(data, centers, scales)` becomes `from_column_parts(...)`, with
  `from_row_parts(...)` available for rows. The `with_centers` and `with_scales`
  shortcuts are removed.
- Both matrix wrappers expose fitted centers and scales through
  `normalization().centers()` and `normalization().scales()` instead of
  matrix-level accessors.
- Both wrappers now return `(data, params)` from `into_parts()` instead of
  `(data, centers, scales)`.
- Column and row parameter `into_parts()` methods now return
  `(dimension, centers, scales)`, preserving the dimension even when both
  vectors are absent.
- `Submatrix<'a, O>` now borrows a logical parent operator instead of storing
  column normalization separately. Read the parent through `as_inner()` and
  selection bounds through `row_range()` and `column_range()`. The submatrix's
  `centers()` and `scales()` accessors are removed; inspect the parent's
  `normalization()` instead.
- `ColumnNormalization` and `RowNormalization` are non-exhaustive. Construct
  custom recipes with `new(center, scale)` instead of struct literals.
- Chain fitting now uses public recipe and fitted-parameter bounds, with
  `fit::<M, P>()` and `fit_apply::<M, P>()` replacing scalar generic arguments.

Normalization recipes can now fit parameters separately with `.fit()` or fit and
wrap data with `.fit_apply()`. Fitted parameters can own their vectors or share
them through `.view()`, so training and validation operators can reuse column
normalization without copying parameters or refitting.

Recipes also compose with `.then()`, with each stage fitting the output of its
predecessors. For new samples, `.for_new_samples()` reuses training column
parameters and refits row stages, while `.apply_frozen()` reapplies all fitted
stages unchanged. Chains containing row stages currently require dense storage.

### Breaking changes

- stabilize normalization and submatrix APIs ([`d4a63cd`](https://github.com/jolars/lazymatrix/commit/d4a63cd2fdcdef4dcd28fde80d7e7232b037a990))
- support sparse row normalization ([`8965030`](https://github.com/jolars/lazymatrix/commit/896503051fcc33abbcc036adbbba03375c77c252))
- simplify normalization constructors ([`6e72816`](https://github.com/jolars/lazymatrix/commit/6e728168531acc3aa7f7e1758a98020343d78615))
- unify normalization operators ([`5d12a79`](https://github.com/jolars/lazymatrix/commit/5d12a79d24a6e1e99c44b8c6d0453187ffc46b78))
- name column normalization types explicitly ([`0fc8486`](https://github.com/jolars/lazymatrix/commit/0fc8486fc3a9de1fb03f0755dbd62f432fe69efc))

### Features

- stream row normalization over Zarr chunks ([`18b8ba4`](https://github.com/jolars/lazymatrix/commit/18b8ba4ece7eb88e100c9863dbeb2bd9ba2edc11))
- stabilize normalization and submatrix APIs ([`d4a63cd`](https://github.com/jolars/lazymatrix/commit/d4a63cd2fdcdef4dcd28fde80d7e7232b037a990))
- add optional BLAS support for `ndarray` ([`64133ec`](https://github.com/jolars/lazymatrix/commit/64133ece7ba3185b9dbc84ed4e9be53b429f39e5))
- support sparse row normalization ([`8965030`](https://github.com/jolars/lazymatrix/commit/896503051fcc33abbcc036adbbba03375c77c252))
- compose ordered normalization recipes ([`ac6d718`](https://github.com/jolars/lazymatrix/commit/ac6d7181546a23cba7ff292c0171bd236a7aa334))
- add owned and borrowed parameter application ([`c58d6c1`](https://github.com/jolars/lazymatrix/commit/c58d6c19efef3b895ad17ded787e63a4fecd9fa0))
- expose normalization recipe fitting ([`e8c71f8`](https://github.com/jolars/lazymatrix/commit/e8c71f85d309fc937ab304401e82198b1f9db6df))
- add dense row normalization ([`6bd0e0d`](https://github.com/jolars/lazymatrix/commit/6bd0e0db48adb1ea0af8ef7f0050f412f861d342))
- **python:** expose normalization methods and parameters ([`c416f6d`](https://github.com/jolars/lazymatrix/commit/c416f6d8b50cd1c5d50ebc556037707239b883f4))
- add raw indexed row selections ([`7d406a2`](https://github.com/jolars/lazymatrix/commit/7d406a25ec1fcb81da85316e42dcf54e7982a6b5))
- support borrowed faer CSC views ([`ae3a867`](https://github.com/jolars/lazymatrix/commit/ae3a867dd62c86a1b6b9eccbebd4c87f55aa4061))

### Bug Fixes

- **ci:** match the pest psm pin in MSRV checks ([`3c7a273`](https://github.com/jolars/lazymatrix/commit/3c7a273820cff821e6f8d9d92b8728c462654cb2))
- **ci:** pin psm for Rust 1.87 checks ([`af0b8f8`](https://github.com/jolars/lazymatrix/commit/af0b8f8a8ded527d09380835287f50eea1a5f709))

### Performance Improvements

- accelerate vector and weighted column reductions ([`517be91`](https://github.com/jolars/lazymatrix/commit/517be914e7ec0b6721dbdfadd2948394b6ab3804))
- accelerate faer and nalgebra column reductions ([`3d784e0`](https://github.com/jolars/lazymatrix/commit/3d784e0bc8c9ba841ddf0fd9efc9449ff2270fc6))
- accelerate contiguous ndarray column reductions ([`e66623a`](https://github.com/jolars/lazymatrix/commit/e66623ae02de1af04827d5816774221706955095))

## [0.9.0](https://github.com/jolars/lazymatrix/compare/v0.8.1...v0.9.0) (2026-10-29)

### Breaking changes

- support sample standard deviation ([`1398bf4`](https://github.com/jolars/lazymatrix/commit/1398bf442d1a95c85a47fc22d506b155ba796bd9))

### Features

- add native PyTorch normalization layer ([`b1cff22`](https://github.com/jolars/lazymatrix/commit/b1cff2276dfc7a8a2fa3caee6df1bab7ceafeba3))
- add borrowed transpose operator views ([`3655898`](https://github.com/jolars/lazymatrix/commit/36558989d5402491a12f3e12d13458f6d782db3e))
- support sample standard deviation ([`1398bf4`](https://github.com/jolars/lazymatrix/commit/1398bf442d1a95c85a47fc22d506b155ba796bd9))
- add named normalization presets ([`98826eb`](https://github.com/jolars/lazymatrix/commit/98826ebaa862c2227c81353115d52d7ba36e02cb))
- add median and quantile-range normalization ([`d862c8a`](https://github.com/jolars/lazymatrix/commit/d862c8a8873378ebe0b707520f2e7989964fff4c))
- add Zarr and weighted submatrix operations ([`646bed8`](https://github.com/jolars/lazymatrix/commit/646bed89bc8520969f506b5dfa85f51ec4b3ff22))
- add batched matrix products ([`82ea2b5`](https://github.com/jolars/lazymatrix/commit/82ea2b5facf3ae9b1cd63e6c901513a96d451a5f))
- add borrowed contiguous submatrices ([`0f34c0e`](https://github.com/jolars/lazymatrix/commit/0f34c0ea8e4291355a8d296f66d1dcfe296d3922))

### Performance Improvements

- borrow unscaled forward inputs ([`ac6938c`](https://github.com/jolars/lazymatrix/commit/ac6938c1b88b12fdd56aced4136743f35bee17f8))
- optimize stable centered dense products ([`5f1b76a`](https://github.com/jolars/lazymatrix/commit/5f1b76a8546063419e0eea54cd93cdee517639db))

## [0.8.1](https://github.com/jolars/lazymatrix/compare/v0.8.0...v0.8.1) (2026-10-26)

### Bug Fixes

- **ci:** remove unsupported sdist flag ([`6b348da`](https://github.com/jolars/lazymatrix/commit/6b348da5c35317385a7001797086dd2bf2d77ac1))

## [0.8.0](https://github.com/jolars/lazymatrix/compare/v0.7.0...v0.8.0) (2026-10-26)

### Breaking changes

- add zarrs 0.23 support ([`a589d43`](https://github.com/jolars/lazymatrix/commit/a589d43e9ed6d9b9f415264eabba1502ab15b3ac))

### Features

- add dense faer weighted Gram and column sums ([`a65a4dc`](https://github.com/jolars/lazymatrix/commit/a65a4dc8f25dc486eb67acee0945735309e497e4))
- add zarrs 0.23 support ([`a589d43`](https://github.com/jolars/lazymatrix/commit/a589d43e9ed6d9b9f415264eabba1502ab15b3ac))
- lower MSRV to 1.84 ([`5a327d6`](https://github.com/jolars/lazymatrix/commit/5a327d667fe8790930f6736aa4f4c1cafcb21491))
- add Python bindings and coordinated releases ([`4e44fa2`](https://github.com/jolars/lazymatrix/commit/4e44fa258d3799b29c1b3e2e94e45972d7d3f82b))

### Bug Fixes

- pin uuid for Rust 1.87 checks ([`f663e68`](https://github.com/jolars/lazymatrix/commit/f663e68cdebe82c85aa84f2f89c0f765d0f5e48d))
- **security:** update undici ([`c44d7a2`](https://github.com/jolars/lazymatrix/commit/c44d7a2ae934a4d94fa9b3cf303aed6c9140ea47))
- **ci:** select compatible sprs for MSRV checks ([`fd13e87`](https://github.com/jolars/lazymatrix/commit/fd13e87c0c92c1bcf5384d2c78c3b34c4ba8d4b1))
- stabilize centered dense products ([`3a1fa16`](https://github.com/jolars/lazymatrix/commit/3a1fa164ed36b970825f2a087030f1de538dbbbc))

## [0.7.0](https://github.com/jolars/lazymatrix/compare/v0.6.0...v0.7.0) (2026-10-20)

### Features

- add CSR operators and sparse SGD example ([`ded5211`](https://github.com/jolars/lazymatrix/commit/ded52118c183e861ff819d5988227a7be6b82270))
- serve Markdown to website agents ([`cbe6d61`](https://github.com/jolars/lazymatrix/commit/cbe6d618adfcc48d34478d827b60e7724d82563e))
- add website agent discovery header ([`d0505ff`](https://github.com/jolars/lazymatrix/commit/d0505ff042aa22f2347354e94979ce259b62b0eb))
- add project website and benchmark comparisons ([`b6aba62`](https://github.com/jolars/lazymatrix/commit/b6aba62cde70c4443c92bcab46ed1dc19e423bec))

### Bug Fixes

- make logos transparent ([`a651788`](https://github.com/jolars/lazymatrix/commit/a65178895c72fda0d0a363ff0245e311342535c2))
- wait for benchmark controls to become ready ([`9a448ca`](https://github.com/jolars/lazymatrix/commit/9a448caec398ee38e53bb073502057b42534363e))
- update website build dependencies ([`8b11f26`](https://github.com/jolars/lazymatrix/commit/8b11f26b6b5f7cf4ab7a57ded062ff00d79fd628))
- invoke the website deployment script ([`7efaaa9`](https://github.com/jolars/lazymatrix/commit/7efaaa92b21ed54b3ba05c2a98a52dee13dd2d90))

## [0.6.0](https://github.com/jolars/lazymatrix/compare/v0.5.0...v0.6.0) (2026-10-08)

### Features

- add eager normalization and dense conversion ([`519190a`](https://github.com/jolars/lazymatrix/commit/519190ad44fbfb82f410eb55c3e27863afcad0d6))
- add normalized product hooks and bounded CSR Gram kernels ([`42a6aef`](https://github.com/jolars/lazymatrix/commit/42a6aef6f053306de7f8a6391ba43f837a25230e))

## [0.5.0](https://github.com/jolars/lazymatrix/compare/v0.4.0...v0.5.0) (2026-10-07)

### Features

- prototype fallible rectangular block reads ([`82e1581`](https://github.com/jolars/lazymatrix/commit/82e1581e30da96511722572e72718174837fa0d1))
- extend fused operators across backends ([`91e06fa`](https://github.com/jolars/lazymatrix/commit/91e06fa2d6e341fe11ed80fd26dbda274e208fbc))
- add borrowed normalized row views ([`effa08c`](https://github.com/jolars/lazymatrix/commit/effa08c1f0535d06d564f4a3bd36be9309d3bbb9))
- prototype fused scaled operators ([`271458e`](https://github.com/jolars/lazymatrix/commit/271458e5f0c774d161f08b7ba8a237b458097b8a))

### Performance Improvements

- speed up sparse centered Gram products ([`ced9620`](https://github.com/jolars/lazymatrix/commit/ced962073b2228e98828129b4b75c9ec12d52f1c))

## [0.4.0](https://github.com/jolars/lazymatrix/compare/v0.3.0...v0.4.0) (2026-09-25)

### Features
- add implicit intercept operators ([`800a3fc`](https://github.com/jolars/lazymatrix/commit/800a3fcde56c489954735b72011ec1faadffb93b))
- add weighted Gram matrix products ([`ea63d8c`](https://github.com/jolars/lazymatrix/commit/ea63d8c789738c08d89967bdf599e058a0c866ad))

### Bug Fixes
- preserve implicit weights in column norms ([`51204f5`](https://github.com/jolars/lazymatrix/commit/51204f5016ccd547635b1ce9e1822b75e4554314))
- clear sparse product destinations ([`d821440`](https://github.com/jolars/lazymatrix/commit/d8214408dbebfb0bb37591591efbdea5167ed7aa))
- make backend version features additive ([`e2ae23e`](https://github.com/jolars/lazymatrix/commit/e2ae23eb2e6e71d82a338a47e8a843f1d02776d7))

## [0.3.0](https://github.com/jolars/lazymatrix/compare/v0.2.0...v0.3.0) (2026-09-22)

### Breaking changes
- add out-of-core matrix support ([`c99caa6`](https://github.com/jolars/lazymatrix/commit/c99caa6b79b284f03afc0ce2e0e4b3ffdce7355b))
- add version-specific backend features ([`b86950e`](https://github.com/jolars/lazymatrix/commit/b86950e4fe35bb5a231a9bfb0c6eeb317ab4b602))

### Features
- add out-of-core matrix support ([`c99caa6`](https://github.com/jolars/lazymatrix/commit/c99caa6b79b284f03afc0ce2e0e4b3ffdce7355b))
- add `SparseRows` for CSR backends ([`4114935`](https://github.com/jolars/lazymatrix/commit/4114935b8d9492491eccec80f81e1d9f67437209))
- add `sprs` backend ([`fe40fee`](https://github.com/jolars/lazymatrix/commit/fe40feebef212069af87467deb4218c8f8840a5f))
- add version-specific backend features ([`b86950e`](https://github.com/jolars/lazymatrix/commit/b86950e4fe35bb5a231a9bfb0c6eeb317ab4b602))
- add `ndarray` backend ([`231a622`](https://github.com/jolars/lazymatrix/commit/231a622ba38df79bef12410b3569da19073080fb))

## [0.2.0](https://github.com/jolars/lazymatrix/compare/v0.1.0...v0.2.0) (2026-09-16)

### Features
- add reusable-output products ([`9df246a`](https://github.com/jolars/lazymatrix/commit/9df246a3cb0dd5a49291a67f0ff696f754ef7e39))
- add opt-in parallelism ([`3f94728`](https://github.com/jolars/lazymatrix/commit/3f94728cbbdac6b10cce896d964750fad77e3104))
- add normalization statistics ([`bc37b8f`](https://github.com/jolars/lazymatrix/commit/bc37b8fce400c45de9092a8884bae3cf08b6fba4))
- generalize column views ([`8fef143`](https://github.com/jolars/lazymatrix/commit/8fef14307d499b78724df9771b8b64939f6501cf))
- add weighted column products ([`8fe5d79`](https://github.com/jolars/lazymatrix/commit/8fe5d79cab891b340f72e1ad9235fe576b8729d7))
- add lazy column operations ([`06dc82a`](https://github.com/jolars/lazymatrix/commit/06dc82a3dfe50082486e18697881d7fede056cc2))
- add vector algebra traits ([`a849b79`](https://github.com/jolars/lazymatrix/commit/a849b79949b53154183537cccbbfd9f5e60995c6))
- add sparse column views ([`a300375`](https://github.com/jolars/lazymatrix/commit/a300375d2bc5fe5b2018b333bfa7ea1bc85f87c0))
- infer dimensions from matrix ([`1c0e158`](https://github.com/jolars/lazymatrix/commit/1c0e15848cd6fa81a8d3b2cba79cb2b78302088c))
- **examples:** least-squares gradient descent on the lazy operator ([`451c99e`](https://github.com/jolars/lazymatrix/commit/451c99e0be095e1c99c86f16fc445c3c7f7d3cf4))
- lazy column-normalized matrix operator ([`45ab747`](https://github.com/jolars/lazymatrix/commit/45ab747f16303ea8bdfeabe29bca4a5a28ad8220))

### Bug Fixes
- define nonfinite statistics policy ([`19e0a10`](https://github.com/jolars/lazymatrix/commit/19e0a105c4af15119607eaddde77133e3f8824e0))
- stabilize column standard deviations ([`2e97084`](https://github.com/jolars/lazymatrix/commit/2e97084c85602443d40ea8ed4fb3596222e530ce))
