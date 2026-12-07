# MFlashKV 代码研读笔记

本文只根据本仓库源码、README、`API_IOLINK.md`、`DESIGN.md`、`target/README.md` 和 `docs/MFlashKV-MiniMax.pdf` 整理。没有改生产代码，没有编译（本环境没有 CUDA、DOCA、CANN、匹配的内核树），也没有加载 `mflashkv_target.ko` 或运行读写示例。数字、布局和调用顺序都以符号为准；对不上的地方写在第 14 节。

阅读基线是 fork `Alex-ai-future/MFlashKV` 的 `main`，HEAD `d9abc9d`（`update ascend v2`）。上游是 `MiniMax-AI/MFlashKV`。许可证是 MIT，版权 2026 MiniMax-AI；内核模块另声明 `MODULE_LICENSE("Dual MIT/GPL")`。论文 PDF 页眉写明 © 2026 MiniMax，正文不是 MIT 代码的一部分。

## 1. 仓库在整个系统里的位置

论文标题是 *MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving*。它描述的是一套模型与存储的联合设计，用来在 HBM–SSD 两级上服务稀疏注意力，而不再依赖一块主机 DRAM KV 层。和本仓库直接对应的是论文第 7 节 “GPU-Driven Access Across Nodes” 以及第 8.5 节的传输测量：GPU 用单边 RDMA 驱动远端 NVMe 队列，把一批 I/O 拆成 submission kernel 和 completion kernel。

论文里还有这些部分，**本仓库没有实现**：

- 2-layer lookahead、Index Branch、Softmax Pool / FP4 索引压缩（第 5 节）
- 每 GPU 一个 exact-LRU 的 HBM cache planner、prefill warm-up（第 6 节）
- MiniMax-M4 的共享 KV 布局本身（16 token × 256 维 FP8 = 4096 字节）只是论文给出的“一次 miss 恰好一次 4 KiB 读”的模型侧理由
- 按 SSD 条带化、读写队列优先级分离的服务策略（模块能在创建队列时设 WRR 优先级，库不会自动分读写队列）
- 第 8 节的端到端吞吐、TPOT 和微基准数字；仓库里没有对应的 benchmark 或测试

因此后面若问“MFlashKV 怎么做 KV offload”，要先分清：仓库是 **accelerator 直接发起的 4 KiB NVMe 块引擎**；论文里的选块、缓存和与推理计算重叠的调度不在这棵树里。

`DESIGN.md` 在 `d9abc9d` 被收成短文，细节以 `API_IOLINK.md` 和代码为准。

## 2. 目录

| 路径 | 作用 |
|---|---|
| `Makefile` | 顶层帮助与转发。默认目标是 `help`。 |
| `README.md` | 构建、示例握手、目标模块加载期间的 SSD 安全规则。 |
| `API_IOLINK.md` | `IoBatch`、结果码、CUDA / Ascend 连接与清理契约。 |
| `DESIGN.md` | 两阶段 batch 与两条后端的短说明。 |
| `include/mflashkv/batch.hpp` | 与 SDK 无关的 `IoRequest` / `IoStatus` / `IoBatch`。 |
| `include/mflashkv/nvme.hpp` | 两端共用的 NVMe SQE/CQE 布局和 CID / wave 算术。 |
| `include/mflashkv/cuda.hpp`、`cuda_link.hpp` | `mflashkv::cuda` 宿主 API 与 link 对象。 |
| `include/mflashkv/ascend.hpp` | `mflashkv::ascend` 宿主 API。 |
| `include/mflashkv/target_uapi.h` | ABI 6、verbs ioctl、`mflashkv_endpoint`。 |
| `include/mflashkv/urma_uapi.h` | URMA ABI 1、`prepare-urma` ioctl。 |
| `src/cuda/` | DOCA GPUNetIO 发起端：宿主连接 + device kernel。静态库 `libmflashkv_cuda.a`。 |
| `src/ascend/` | AIV/UDMA 发起端。共享库 `libmflashkv_ascend.so`。 |
| `examples/cuda/`、`examples/ascend/` | 各一个单块 read / write。 |
| `target/` | `mflashkv_target.ko`、`target_ctl`、可选 `target_hbm`。 |
| `docs/MFlashKV-MiniMax.pdf` | 论文，35 页。 |

没有测试目录，也没有任何 vLLM / LMCache / connector 代码。

## 3. 端到端数据路径

两边的应用契约相同，传输不同。

```
应用
  为每个 IoLink 准备 device 上的 IoRequest[]、uint32 count、IoStatus[]
  把若干 IoBatch 排成 device 数组（一个 link 在一次执行里只出现一次）
  在原生 stream 上依次入队：
      submit_batches   // 读 count，发出第一波
      （可以插入与本次 I/O 无关的计算）
      finish_batches   // 收完第一波，再发出并收完后续波
        │
        ├─ CUDA：一个 warp / link，经 DOCA GPUNetIO 对 RoCEv2 RC QP 下单边 RDMA
        └─ Ascend：一个 AIV / link，经本卡 UDMA 访问本机 CPU URMA segment
        │
目标机 mflashkv_target.ko
  独占 NVMe 控制器，NSID 1
  每个 QID：SQ、CQ、每 SQ 槽一个 4 KiB staging slot、SQ tail doorbell、CQ head doorbell
  数据路径上没有 CPU 轮询线程
        │
SSD 控制器自己取 SQE（PRP1 = 该 staging slot 的 SSD DMA 地址），做 4 KiB 读或写
```

加速器**不把 NVMe PRP 指到 GPU/NPU 的 payload**。PRP1 永远是目标侧 staging slot 的 SSD DMA 地址（`data_dma[i]` / `slot_dma[i]`）。Payload 在加速器内存和 staging 之间另走 RDMA Read/Write（CUDA）或 UDMA（Ascend）。SSD 只和 staging、doorbell 打交道。

一次 `submit_batches` 的 `Operation` 作用于这次 launch 的全部 batch：要么全是 Read，要么全是 Write。一个 `IoBatch` 里不能混读写。

### 3.1 CUDA 读，第一波

符号都在 `src/cuda/batch_kernels.cu`、`src/cuda/batch.cuh`、`src/cuda/rdma.cuh`。

1. `submit_batches` 在给定 `cudaStream_t` 上启动 `issue<<<num_batches, 32>>>`。`blockIdx.x` 选择 `IoBatch`。32 线程是一个 warp，`detail::group()` 取 lane。
2. Warp 读 device 标量 `*requests.count`。`nvme::wave_size` 为 `min(remaining, depth-1)`。`count > capacity` 或 link 已 `state.fault` 时这一波不提交。
3. `submit_wave` 检查 `block_id < remote.nvme.block_count`。写路径若发现同一 `lkey` 且地址按 4096 连续，走一条大 RDMA Write；否则按最多 16 个 SGE（`kReadSge`）散成若干 WQE。读路径在 submit 时**不**搬 payload。
4. 每个请求在 GPU `LocalStorage::nvme_sq_staging` 里填一条 64 字节 `nvme::Command`：opcode、CID、NSID、`prp1 = data_dma[波内下标]`、`slba`、`nlb`。写命令带 FUA。结果先写成 `IoCode::Pending`。
5. `publish_nvme_sq` 把 SQE 用 RDMA Write 放到远端 SQ（跨 ring 时拆成两段），再对最后一条 SQE 做一次 RDMA Read（8 字节，进 `RdmaQueue::ordering_scratch`，值不使用），然后带 fence 的 RDMA Write 把新 tail 写到 SQ doorbell。同一条 RC QP 上这些 WQE 按序排列；fence 让 NIC 在 doorbell 之前看见 SQ 内容。这里的 WQE 是 unsignaled，要等 finish 里下一串 signaled WQE 一起回收。
6. 未进入第一波的项被写成 `NotCompleted`；若 link 已 fault，则写成 `TransportError`。`submit.count == 0` 时 finish 直接返回，link 空闲。

SSD 随后自行取指、把 4 KiB 搬进或搬出 staging，并写 CQE。这段时间 GPU 可以跑同一条 stream 上、夹在两次 launch 之间的其他 kernel。

### 3.2 CUDA 收尾

`finish_batches` 启动 `finish<Pipelined>`，仍是每个 batch 一个 32 线程 CTA。模板参数来自 `ReadPolicy`，在入队或 graph capture 时选定，覆盖该次调用的所有 link、所有波。

`finish_wave` 循环直到本波 CQE 收齐：

- 用 RDMA Read 把 CQ 从 `cq_head` 起的一段（以及绕回的第二段）拉到 `nvme_cq_snapshot`。
- **Fused**（默认，且仅对读）：同一串 WQE 里再按 SGL 去读 staging 页。API 写明轮询可能重读尚未完成的页，以及它们之间的页；目标地址可能在最终 CQE 到达前就被改写。`Success` 在 `consume_cq` 里、NIC 这一串完成后根据 status 填写。使用数据必须等 finish 所在的 stream 依赖结束，并且只消费 `Success`。
- **Pipelined**：先只读 CQ。`consume_cq` 对成功的读只做标记，不写 `Success`。`fetch_ready` 再按已完成且仍为 `Pending` 的槽分组读页，页 DMA 完成后再写 `Success`。
- 写命令始终只读 CQ（`pipelined` 被强制成 false，因为 `pipelined = Pipelined && read`）。
- CQE 用 phase bit、`sq_id == qid`、`sq_head < depth`、CID 相对 `base_cid` 的槽位，以及 bitmap 去重。status 的低 1 位是 phase；`status >> 1` 非零则为 `NvmeError`，`nvme_sct = (status >> 9) & 7`，`nvme_sc = status >> 1` 的低 8 位。
- 每波都会 RDMA Write CQ head doorbell。只有“本波全部是 NVMe 错误”或 NIC SQ 已经没有空位时，这个 WQE 才 signaled 并在本波里 `await_nic`。否则 unsignaled，由同一 QP 上稍后的 signaled WQE 回收。这是 `rdma.cuh` 里的显式策略，不是漏等。

第一波成功后，`finish` kernel **自己**再 `submit_wave` 剩余请求，直到 `count` 耗尽或某一波失败。所以“两阶段”指的是宿主看到的两次 launch；一次 finish 内部仍可能有多波，波次数由 queue depth 决定，不是固定两波。

传输错误、非法 CQE 或超时会把 `DeviceLink::state.fault` 置 1，本波仍为 `Pending` 的项改成 `TransportError`，后续波不再发。更早的波和其他 link 的结果保留。超时起点是 `submit_wave` 发布 NVMe 命令时的 `clock64` 全局计时器，加上 `ContextOptions::timeout_ns`（默认 5 秒）。第一波的计时包含 submit 与 finish 之间的间隔。

### 3.3 Ascend 路径

Device 协议在 `src/ascend/queue_protocol.hpp`，UDMA 在 `src/ascend/queue_udma.cpp`。深度编译期固定为 `mflashkv::ascend::depth = 256`。

`submit_batches` / `finish_batches` 通过 `aclrtGetFuncBySymbol` + `aclrtLaunchKernelWithArgsArray` 启动 `udma_submit_kernel` / `udma_finish_kernel`。两个 kernel 都标了 `[[bisheng::core_ratio(0, 1)]]`，`GetBlockIdx()` 选择 batch。`ascend.hpp` 写明一个 AIV worker 驱动一个 link。

`protocol::publish`：

1. 在 link 本地 `staging[]` 填 NVMe 命令，PRP 用 `geometry.slot_dma[波内下标]`。
2. 写操作时，对每一页调用 `UdmaTransfers::write_page`，写到 URMA data segment 的 `slot * 4096`。每一页自己等完成。
3. 把 SQE 写到远端 SQ（绕回则两段）。
4. `read_sq_word` 读回最后一条命令的 **4 字节** 到 `ordering_word`（CUDA 对应位置是 8 字节，两边不一致，见第 14 节）。
5. 写 SQ doorbell。

`protocol::retire` 更接近 CUDA 的 Pipelined，没有 Fused 策略参数：

1. 按 CQ head 读一段不跨 phase 的 CQE。
2. phase 不匹配则记一次 stale poll，`LinkOptions::max_polls`（默认 100000）用尽则失败。
3. 写命令在 CQE 成功时直接 `Success`。读命令先收集槽号，`read_pages` 把这些页作为一组 UDMA WQE 提交，只有最后一条请求 completion；整组成功后才对每页写 `Success`。
4. 写 CQ doorbell。失败则 `link.fault = 1`，尚未完成的 `Pending` 改为 `TransportError`。

`finish` 在 retire 成功且还没到 `batch_count` 时继续 `publish` 下一波。与 CUDA 相同，第一波在 submit kernel，其余波在 finish kernel。

UDMA WQE 由 `UdmaTransfers::prepare` 手写 8 个 `uint64_t`，不用 DOCA。目标 EID 按字节反转后写入（`urma_host.cc` 的注释）。完成位是 `1u << 5`。其余控制位（`2u | (1u << 3)` 以及 dword0 的 bit 28/29）源码没有命名，这里不解释成具体语义。

Ascend 没有 CUDA 那种纳秒 deadline。完成等待是 device 上最多 1000000 次 CQE 轮询（`submit_and_wait`），NVMe CQ 的空转上限是 `max_polls`。

## 4. IoLink 与队列所有权

“一个 IoLink 拥有一个 NVMe I/O queue pair”是 README 的原话。实现上要分成本地传输队列和远端 NVMe 队列。

### 4.1 应用拥有什么

- Payload 内存：CUDA 是调用者 `cudaMalloc`（或任何本 context GPU 上的 device 内存）后再 `register_buffer`；Ascend 是已注册的 symmetric HBM，请求里 `lkey = 0`。
- 每个请求选哪个 link：`IoBatch.link` 指向该 link 的 device 对象。库不会根据 `block_id` 选盘或选队列。
- 请求数组、count、结果数组的分配和生命周期。count 从 submit 到 finish 必须稳定。写目的块必须互不重叠；读可以重叠目的地址，但调用者要自己定序（`API_IOLINK.md`）。
- 一次执行期间独占该 link。同一 link 出现在同一次 launch 的两个 batch 里会让两个 warp/AIV 同时改同一套 SQ/CQ 游标，库不检测。

库拥有的是控制面资源，不是 payload：

| | CUDA `mflashkv::cuda::IoLink` | Ascend `mflashkv::ascend::IoLink` |
|---|---|---|
| 宿主对象 | 不可复制。`context`、`link_id`、`local`、`remote`、`device`、`resources` | 不可复制。`device`、`connection` |
| Device 对象 | `DeviceLink`，继承空基类 `IoLinkDevice`，`cudaMalloc` 由库持有 | `DeviceLink`，放在调用者提供的 64 字节对齐 symmetric HBM 里，大小 `link_storage_bytes()` = `sizeof(DeviceLink)` |
| 本地传输 QP | 一个 DOCA RC QP + 一个 CQ（`doca_verbs_qp` / `doca_verbs_cq`），external datapath，GPU SM doorbell | 一个 HCCP 用户态 jetty（`CONN_RM`）+ NPU CQ，外加一个仅用于导入的 CPU URMA jetty |
| 远端 NVMe QP | endpoint 里的一个 QID（1..160） | 同一个 QID，深度必须是 256 |
| 块范围 | `LinkOptions::first_block` / `block_count`。`block_count == 0` 表示从 `first_block` 到 NS 末尾 | 同左 |
| 故障位 | `DeviceLink::state.fault`，粘滞，直到丢掉这个 device 对象 | `Link::fault`，同样粘滞在那块 HBM 里 |

`IoLinkDevice` 本身是空类型，只为了让 `IoBatch.link` 不依赖任一 SDK。Kernel 再向下转型成具体的 `DeviceLink`。用错后端去解引用是未定义行为；API 要求 link 和 launch 属于同一后端。

CUDA 的 `IoContext` 拥有 DOCA verbs context 和 PD。同一 context 上的宿主调用必须由调用者串行化。一个 context 可以有多个 link，每个 link 一个本地 QP，指向不同的远端 QID（同一远端 QPN+GID 再 `prepare_link` 会返回 `-EEXIST`）。

Ascend 没有 context 对象。每个 `open_link` 自己建一套 CPU URMA context 和 HCCP context。示例为了 symmetric heap 拉起两个 ACLSHMEM rank，但库的数据路径不调用 shmem；rank 1 只参与分配和 teardown。

### 4.2 目标侧谁拥有队列

`target/mflashkv_target.c` 的 `targets[MFLASHKV_MAX_TARGETS][MFLASHKV_QPS]`，最多 8 个控制器、每控制器最多 160 个 I/O QP。`targets[ssd][0]` 保存 BAR、admin queue 和控制器生命周期；循环里把 `ssd` 和 `bar` 复制到每个 QID。用户可见 QID 从 1 开始，等于数组下标 + 1。QID 0 是 admin queue，深度 16（源码里的宏 `DEPTH`，不要和 `MFLASHKV_DEPTH` 或模块参数 `queue_depth` 混淆），只由 CPU 在初始化时使用。

I/O 完成不走 MSI。初始化时 `INTMS` 写成全 1。发起端用 RDMA/UDMA 读 CQ 内存。模块注释写明 “No CPU per-I/O proxy”。

## 5. 4 KiB 块如何编址

常量：`mflashkv::kBlockBytes = 4096`。

`IoRequest.block_id` 是 **相对该 link 的 `first_block` 的、从 0 起的 4 KiB 块号**，不是 NVMe LBA，也不是字节偏移。

`nvme::fill_rw`（`include/mflashkv/nvme.hpp`）：

- `lbas = 4096 / lba_bytes`
- `slba = (first_block + block_id) * lbas`
- `nlb = lbas - 1`（NVMe 的 NLB 是 0-based 扇区个数）
- `prp1 = slot_dma`，`prp2 = 0`。传输长度恰好一页，不需要 PRP list
- 写：`opcode = 0x01`，`control = 1 << 14`（FUA，`kForceUnitAccess`）
- 读：`opcode = 0x02`，`control = 0`
- `nsid` 来自 endpoint。目标模块只启用 NSID 1

目标在 Identify Namespace 时读取当前 LBA format：拒绝端到端保护（`dps`）和 metadata（`lbaf.ms`），LBA 大小指数必须在 9..12，即 512、1024、2048 或 4096 字节。`ns_blocks` 是 NSZE，单位是 LBA。link 的 4 KiB 块总数是 `ns_blocks / (4096 / lba_bytes)`。`first_block` 越界或 `block_count` 超出剩余范围时，CUDA `import_endpoint` 返回 `-EINVAL`，Ascend `initialize_udma_link` 返回 `-ERANGE`。

因此：

- LBA 为 4096 时，一个请求的 SLBA 就是绝对 4 KiB 块号。
- LBA 为 512 时，一个请求覆盖连续 8 个 LBA，仍用一个 PRP、一块 4 KiB staging。
- 示例把 `first_block` 留成 0，命令行里的块号就是 namespace 1 起点起算的 4 KiB 块。块 0 可能是分区表或文件系统元数据。

Staging 槽按下标与 **波内请求序号** 对齐，不与 SQ ring 槽对齐。`data_dma[i]` 配第 i 条本波命令；SQE 则写到 `sq_tail` 起的环上。波大小最多 `depth - 1`，留一个 SQ 槽区分满和空。下一波复用 staging 0..n-1，因为上一波要等 CQ 收完才发。CUDA 的 data MR 把多个最多 1 MiB 的 chunk 映射成一块连续 IOVA，注释说明 slot i 在 `data.addr + i * 4096`，即使跨 chunk。SSD 侧地址是另一套 DMA mapping，两者指向同一块物理 staging。

CID：两端都用 `advance_cid`，在 `[0, 65534]` 上按模 65535 前进，避开 `0xffff`。`cid_slot` 把 CQE 里的 CID 映射回本波下标。这与 NVMe 完成乱序无关。

`block_id` 越界或 NIC/UDMA 队列放不下时，`submit_wave` / `publish` 在尚未下发命令和 payload 时返回失败，对应结果保持或写成 `NotCompleted`。写块是否重复由调用者保证，库不检查。

## 6. 共享描述符与状态布局

### 6.1 应用描述符（`batch.hpp`）

两端和宿主都能 include，不必带 CUDA 或 CANN。Bisheng 下指针带 `__gm__`。

`IoRequest`，`sizeof == 24`：

| 偏移 | 字段 | 含义 |
|---|---|---|
| 0 | `uint64_t block_id` | 相对 link 的 4 KiB 块 |
| 8 | `uint8_t* address` | 本端设备上这一页的绝对地址 |
| 16 | `uint32_t lkey` | CUDA MR 的 lkey；Ascend 必须为 0，由 link 提供传输凭证 |
| 20 | （填充） | 凑满 24 字节，没有单独字段 |

`IoStatus`，`alignas(64)`，`sizeof == 64`：

| 偏移 | 字段 | 含义 |
|---|---|---|
| 0 | `IoCode code` | `Pending=0, Success=1, NvmeError=2, TransportError=3, NotCompleted=4` |
| 4 | `uint8_t nvme_sct` | NVMe status code type |
| 5 | `uint8_t nvme_sc` | NVMe status code |
| 6 | `uint16_t reserved` | |
| 8..63 | 填充 | 让相邻结果落在不同 AIV cache line。注释要求从旧的 8 字节布局迁移的调用者重编 |

`RequestView`：`items`、`count`（device 上一个 `uint32_t`）、宿主侧的 `capacity`。`IoBatch` 是 trivially copyable：`link`、`requests`、`results`。`results[i]` 描述 `items[i]`。数组必须按 `alignof(IoStatus)` 对齐。

`count == 0` 时 kernel 不改结果数组，link 保持空闲。重放前如果要避免读到上一次的状态，调用者应自己初始化结果。`count > capacity` 时，submit 拒绝该 batch，只在 capacity 范围内写 `NotCompleted`（已 fault 则写 `TransportError`）。

### 6.2 NVMe 线上格式（`nvme.hpp`）

只支持小端，否则预处理直接 `#error`。

- `nvme::Command`：64 字节，16 字节对齐。`prp1` 在偏移 24，`slba` 在 40，`nlb` 在 48，`control` 在 50。与 NVMe 的 SQE 一致，但只填了读写需要的字段。
- `nvme::Completion`：16 字节。`sq_head` 在偏移 8，`status` 在 14。

这些结构是 staging / snapshot 用的，不是应用请求。

### 6.3 目标 endpoint（ABI）

`MFLASHKV_ABI` 为 6。`mflashkv_endpoint`：

- `abi`、`qpn`、16 字节 `gid`
- 五个 `mflashkv_region`：`sq`、`cq`、`data`、`sqdb`、`cqdb`。每个 region 是 `{addr, rkey, bytes}`，地址是 RNIC IOVA，不是 CUDA 指针，也不是 SSD DMA 地址
- `data_dma[2048]`：每个 4 KiB slot 的 **SSD** DMA 地址。数组长度始终是 `MFLASHKV_DEPTH`（2048），实际有效项数是该 QID 的 `depth`
- `ns_blocks`、`lba_bytes`、`db_stride`、`qid`、`depth`、`buffer_slots`、`nsid`
- `buffer_kind`：0 DRAM，1 HBM
- `path_mtu`：字节，256..4096 且为 2 的幂。ABI 6 把 MTU 放进原先保留的字段；两端必须一起升级，并重新导出 endpoint

ioctl 号不携带结构体大小（结构大于 ioctl 的 14 位 size 域）。双方都按 `sizeof(mflashkv_request)` 拷贝。命令：`MFLASHKV_QUERY/PREPARE/CONNECT/STOP/SET_HBM`，URMA 另有 `MFLASHKV_URMA_PREPARE`。

`mflashkv_urma_endpoint`（`MFLASHKV_URMA_ABI` 1）嵌入整个 `mflashkv_endpoint`，RoCE 的 qpn/gid/rkey 不用。真正的能力在 `regions[]`：SQ、CQ、SQDB、CQDB，以及每个 data chunk 一段。每段带 EID、VA、长度、attr、token id、明文 token，以及逻辑子区域的 `addr/bytes`。Segment 的硬件授权按页。Doorbell 的逻辑长度是 4 字节，但 **整页授权会盖住相邻 doorbell**。token 只能给这个队列的所有者。

Endpoint 文件含访问密钥，模式 0600，应放在私有目录，经受控通道拷贝。

### 6.4 CUDA link 的 device 状态

`cuda_link.hpp` 里的 `DeviceLink` 还包括：

- `LocalStorage`：4 KiB 对齐，含深度为编译期 `MFLASHKV_IO_DEPTH` 的 SQ staging、CQ snapshot，以及两个 doorbell 值
- `RemoteNvme` / `RemoteMemory`：几何信息和五个 region 的设备副本，外加 `data_dma[]`
- `NvmeState`：`sq_tail`、`cq_head`、`cq_phase`（初值 1）、`next_cid`
- `NicState`：`sq_reclaim_index`、`sq_pending_blocks`（单位是 WQEBB，不是 WQE 个数）
- `SubmitState`：在飞波的 `count`、`base_cid`、`op`、`deadline_ns`。`count == 0` 表示没有在飞的波
- `LinkStatistics`：提交数、CQ 读轮次、数据页读取数、doorbell 次数、RDMA op 数、batch 数、失败数。同步之后在 device 结构里累加；库不会自动拷回宿主。要看统计需要自己 `cudaMemcpy` 整个 `DeviceLink`

`LinkLifecycle`（宿主）：`Empty`、`Prepared`、`Ready`、`Closing`、`RecoveryRequired`。这是控制面状态，不是 `state.fault`。`query_link_state` 只返回这个枚举。

## 7. 连接与 launch API

宿主函数返回 `0` 或负的 errno。两边都把 `-EOWNERDEAD` 定义成 `kProcessExitRequired`。

### 7.1 `mflashkv` 命名空间

没有连接函数。这里只有 `Operation`、`IoCode`、`IoRequest`、`IoStatus`、`RequestView`、`IoBatch`、`kBlockBytes`，以及 `mflashkv::nvme` 的命令布局。`IoBatch` 的典型写法：

```cpp
mflashkv::IoBatch batch{link.device, {d_items, d_count, capacity}, d_results};
```

`d_batches` 本身也必须在 device 上。CUDA 的 `issue` 和 Ascend 的 kernel 都按 `batches[blockIdx]` 直接读，宿主不会把描述符数组拷进设备。

### 7.2 `mflashkv::cuda`

头文件 `include/mflashkv/cuda.hpp`，实现 `src/cuda/host.cc` 与 `src/cuda/batch_kernels.cu`。

| 函数 | 行为 |
|---|---|
| `create_context(ContextOptions, IoContext**)` | 选定 GPU、HCA 名、RoCEv2 GID index。检查 compute capability major ≥ 9，以及 `CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING >= CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER`。打开 DOCA verbs context 和 PD，记下端口 active MTU 与可选的 OOO RW 能力。失败也会 `close_context` 做清理。 |
| `register_buffer` / `unregister_buffer` | `ibv_reg_mr(..., IBV_ACCESS_LOCAL_WRITE)`，并设 `CU_POINTER_ATTRIBUTE_SYNC_MEMOPS`。返回地址和 lkey。只注册 payload。描述符、count、结果不必注册给 NIC。注销前要结束 DMA 和 graph 引用，并 `cudaDeviceSynchronize`。 |
| `prepare_link` | 校验并导入目标 endpoint，创建本地 CQ/QP，把 QP 走完 INIT → RTR → RTS（PSN 0，ack timeout 14，retry 3，RNR retry 3，`min_rnr_timer` 12，`max_rd_atomic` 取 context 的 `rd_atomic`）。分配并注册 `LocalStorage` 和 `RdmaQueue`，把 `DeviceLink` 拷到 GPU。向调用者写出 **本端** peer：`abi`、选定的 `path_mtu`（本地上限与目标上限的较小值）、`qid`、本地 `qpn` 和 `gid`。 |
| `activate_link` | 仅把生命周期从 `Prepared` 改成 `Ready`。不再修改 QP。注释要求目标已经确认连接之后才调用。 |
| `query_link_state` / `close_link` / `close_context` | 见清理。`close_context` 成功后，其下所有 link 和 buffer 句柄失效。 |
| `submit_batches(d_batches, n, stream, op)` | `n == 0` 返回 0，不启动 kernel。否则 `issue<<<n, 32, 0, stream>>>`。 |
| `finish_batches(..., ReadPolicy = Fused)` | `finish<false>` 或 `finish<true>`，同样 `<<<n, 32>>>`。 |

`ContextOptions` 还有 `timeout_ns`（默认 5e9）、`rd_atomic`（默认 16，必须与目标一致，且 1..16）、`port`（默认 1）、`path_mtu`（0 表示用端口 active MTU）、`traffic_class`。

QP 属性里若设备支持 `DOCA_VERBS_QP_ORDERING_SEMANTIC_OOO_RW`，会打开 OOO。SQ 深度是 `kRnicRing`，等于编译期 queue depth（小于 128 时抬到 128）。`kReadSge = 16`。Send DBR 模式是 `DBR_VALID`，doorbell 路径是 `DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB`。GPU 通过 `cudaHostRegister`（MMIO 用 `cudaHostRegisterIoMemory`）映射 SQ、DBREC 和 UAR。

`prepare_link` 在目标 CONNECT 之前就把本地 QP 置为 RTS。目标此时仍停在 INIT，要等 `target_ctl connect` 才 RTR/RTS 并提交 5 个 `IB_WR_REG_MR`。示例用“写 peer.bin → 人工确认目标已 connect → 按 Enter → `activate_link`”把这个顺序交给操作者。库不会在 `submit_batches` 时检查 `Ready`。

清理顺序（API）：先停提交并退役 graph，再 `close_context`。它先把每个 QP 改到 ERR，再同步 GPU，释放 MR、QP、CQ、GPU 控制块，最后销毁 PD 和 verbs context。失败时资源仍由库持有，应重试；`-EOWNERDEAD` 必须退出进程。部分初始化失败后也要调用对应的 close。远端 SSD 要单独 `target_ctl stop`。

Graph：示例在同一条 non-blocking stream 上 capture submit+finish，再 instantiate、launch 一次。重放时只改 device 上的请求和 count，保留注册和 link 独占。Capture 失败要结束 capture 并丢掉 graph。`launch_status` 把 capture 错误映射成 `-ECANCELED`，其他 CUDA launch 错误映射成 `-EIO`。宿主返回 0 只表示入队成功。

### 7.3 `mflashkv::ascend`

头文件 `include/mflashkv/ascend.hpp`。宿主逻辑在 `src/ascend/link.cc`、`queue_host.cc`、`urma_host.cc`；device 在 `queue_udma.cpp`。

| 函数 | 行为 |
|---|---|
| `link_storage_bytes` | `sizeof(DeviceLink)`。调用者分配对齐到 64 的 registered symmetric HBM。 |
| `open_link(LinkOptions, endpoint, storage, IoLink*)` | 校验 endpoint，在 HCCP 设备列表里按 IPv6 文本找到源 EID，打开 CPU URMA（RM JFR/jetty），打开 NPU HCCP context、CQ、jetty，用 CTP 把目标 jetty import 进 NPU（`RaGetTpInfoListAsync` + `urma_get_tp_list` + `RaCtxQpImport`），再把 `DeviceLink` 镜像 `aclrtMemcpy` 到 storage。 |
| `close_link` | 先拆 HCCP（unimport、QP、CQ、context），再 `urma_delete_jetty/jfr/jfc/context`。 |
| `submit_batches` / `finish_batches` | 同上，stream 类型是 `aclrtStream`。opcode 在宿主转成 `nvme::kRead` 或 `kWrite` 再传给 kernel。 |

`LinkOptions`：`physical_device`（HCCP 的物理 NPU 号，不一定等于 ACL ordinal）、`cpu_device`（导出 target segment 的 CPU URMA 设备名）、`source_eid`、`first_block`、`block_count`、`max_polls`。

`initialize_udma_link` 拒绝：URMA ABI 或 NVMe ABI 不匹配、`depth != 256`、`buffer_slots != 256`、`data_chunks != 1`、`buffer_kind != DRAM`、LBA 不能整除 4096、EID 不一致、CQ 不是只读、其他 region 不是读写、token 不是明文、token id 不符合 `UDMA_TID_SHIFT`。深度 256 时 data pool 正好 1 MiB，等于一个 `MFLASHKV_DATA_CHUNK_BYTES`，所以 `data_chunks` 为 1。更大的队列深度即使目标模块能建，这条发起端也不接受。

CPU 侧 jetty 的 JFS/JFR 深度只有 32，传输模式 `URMA_TM_RM`。它用来和 NPU 交换 TP，不是 NVMe 数据面。NPU SQ 深度是 `shm::UDMA_SQ_DEPTH_DEFAULT`（来自 ACLSHMEM 头，仓库未内嵌具体数值），并 `static_assert` 它 ≥ 256。WQEBBs = 该深度 × `shm::UDMA_MAX_SQE_BB_NUM`。`open_npu` 还要求 WQEBB 和 CQE 都是 64 字节，否则 `-EPROTO`。

清理：`-EIO` 表示 CPU URMA 资源还在，保留分配并重试。`kProcessExitRequired` 表示 HCCP teardown 失败，symmetric HBM 和 target 注册要留到进程退出。`open_link` 失败但 `link.connection` 已写入时，用 `close_link` 收尾。

文档要求：**用过的 NVMe 队列不能直接再 open**。新 link 假定队列处于初始 head/tail/phase。重连前要 stop 并重新初始化目标，导出新的 endpoint 文件。示例也要求每次新的 rank 对使用空闲的 `SHMEM_UID_SESSION_ID` 端口。

## 8. 目标模块接管 NVMe 控制器时做什么

源文件 `target/mflashkv_target.c`，verbs 后端 `target/transport_verbs.h`，URMA 后端 `target/transport_urma.h`，用户态控制 `target/target_ctl.c`，HBM 所有者 `target/target_hbm.c`。控制节点是 misc 设备 `/dev/mflashkv_target`，权限 0600。ioctl 需要 `CAP_SYS_RAWIO`。

### 8.1 加载时

模块**不会**自己解绑内核 `nvme` 驱动。`nvme_start` 要求 `pci_dev->driver == NULL`，否则 `-EBUSY`。还要求 class 为 `PCI_CLASS_STORAGE_EXPRESS`，vendor 为 `0x1e3b`、`0x144d` 或华为 `0x19e5`（`PCI_VENDOR_ID_HUAWEI`）。源码没有给前两个 vendor 写厂商名。

然后：

1. `pci_enable_device_mem`，申请 BAR0，设置 64-bit DMA mask，`pci_iomap`。
2. 读 `CAP`。内存页必须是 4096（`PAGE_SIZE == 4096` 且 `CAP.MPSMIN == 0`）。`CAP.MQES + 1` 必须盖住配置的最大队列深度。`CAP.CSS` bit0（NVM command set）必须置位。BAR 必须盖住 admin 加全部 I/O doorbell。
3. `__module_get`，把 CC 写 0，等待 `CSTS.RDY` 落下。这一步复位控制器和内存中的队列，**没有 Format NVM，也不擦介质**。README 据此说接管保留盘上数据。
4. 分配 3 页 coherent admin 内存（SQ、CQ、Identify 缓冲），深度 16。屏蔽全部中断，写 AQA/ASQ/ACQ，CC 以 `EN=1`、IOSQES=6（64B 命令）、IOCQES=4（16B 完成）重新使能。可选 WRR 的 AMS。
5. Identify Controller，序列号必须与模块参数 `serials[]` 在 trim 后完全一致，否则 `-ENODEV`。
6. Identify NSID 1，记录 LBA 大小和 NSZE。
7. 可选：Set Feature Arbitration，并 Get Feature 读回核对。
8. Set Feature Number of Queues，要求控制器给出的 SQ/CQ 数量不少于 `queue_count`。
9. DRAM 模式：每个 QID 立刻 `dma_alloc_coherent` SQ+CQ 和 data chunk（每 chunk 至多 1 MiB），data 填 `0xa5`（这是 staging，不是盘），`create_io_queues`（先 CQ 后 SQ，PC=1 物理连续）。HBM 模式：此时不建 I/O 队列，只记下几何信息，等 DMA-BUF。

`bdfs[]` 与 `serials[]` 一一对应，BDF 字符串长度必须是 12（`0000:01:00.0` 这种形式）。最多 8 个控制器。`queue_count` 默认 **160**，不是示例里的 1。`queue_depth` 默认 256，合法值 256/512/1024/2048；`queue_depths[]` 可按 QID 覆盖。

初始化失败且 `target_stop` 也失败时，生命周期变成 `RECOVERY_ONLY`：模块留在内核里，只接受 QUERY 和 STOP。不要在这种状态下强行 `rmmod`。`module_exit` 只 `misc_deregister`，不调用 `target_stop`；控制器持有期间的 `__module_get` 用来挡住卸载。

### 8.2 verbs：PREPARE 与 CONNECT

`transport_prepare`（`RDMA_DRIVER_MLX5`）：

- 按 HCA 名取设备，读端口 active MTU，再与模块参数 `path_mtu` 取最小，写入 endpoint。
- GID 必须是 `IB_GID_TYPE_ROCE_UDP_ENCAP`，且与导出的 GID 一致。
- 创建 PD、CQ（32、direct poll）、RC QP。QP 先到 INIT，允许远端读写。SQ 只有 16 个 WR，因为目标 CPU 不在数据路径上发 I/O，这 16 个只用于后面的 REG_MR。
- 为 SQ、CQ、data、SQ doorbell、CQ doorbell 各准备一个 bounded FastReg MR。Doorbell 用 `dma_map_resource` 映射 BAR 里恰好 4 字节：SQ 在 `DBS + (2*qid)*stride`，CQ 在下一项。
- DRAM data 是跨 chunk 的一个 MR。HBM 则从 GPU DMA-BUF 的 NIC 映射里切出对应区间。
- 状态变为 `MFLASHKV_PREPARED`。MR 尚未 REG，对端还不能用这些 rkey。

`transport_connect` 读入发起端 peer 文件：

- 核对 ABI、QID、QPN、peer 的 `path_mtu` ≤ 目标已导出的上限。
- `rdma_resolve_ip` 解析以太网下一跳（含 VRF），写进 RoCE AH。
- QP → RTR → RTS。`max_rd_atomic` 使用模块参数 `rd_atomic`，并夹紧到 1..16。**加载时并不检查该参数范围**；发起端 `create_context` 会拒绝 0 和大于 16。两端文档要求配置成同一个值。
- 对 5 个 MR 各 post 一个 signaled `IB_WR_REG_MR` 并 poll CQ。成功后状态 `MFLASHKV_CONNECTED`，日志写明没有 request polling worker。
- QP fatal / request err / access err 异步事件把 `faulted` 置位。`QUERY` 也会再 `ib_query_qp`，状态不符则标 FAULTED。注释说 QUERY 只是快照，返回后 QP 仍可能立刻失败。

DRAM verbs 还有一条支持边界：用 Linux 单 buffer DMA API 把 coherent 队列和 slot 映射给 RNIC，要求 CPU 地址是直接映射。IOMMU 若返回 vmalloc 式的重映射地址，这条路径不支持（`target/README.md`）。

### 8.3 URMA：只有 PREPARE

`make target TRANSPORT=urma` 定义 `MFLASHKV_TARGET_URMA`。此构建拒绝 `hbm=1` 和 `ssd_hcas`，也不实现 `MFLASHKV_PREPARE` / `MFLASHKV_CONNECT`（返回 `-EOPNOTSUPP`）。`transport_connect` 固定 `-EOPNOTSUPP`，注释写明 Jetty import 在用户态控制面（也就是 Ascend `open_link`）。

`prepare-urma` 用 `ubcore_register_seg`，`non_pin=1`，内核 context，明文 token。SQ 和 payload 可读写，CQ 只读，doorbell 可读写。注册的是 coherent 分配和 `pci_iomap` 出来的 BAR。`STOP` 先 `ubcore_unregister_seg` 再释放队列和 BAR。注销失败则映射保持，供恢复。

### 8.4 HBM 目标

`make target-hbm` 在 verbs 模块之外编译 `target_hbm`。加载时加 `hbm=1`。`target_hbm GPU INDEX [QID...]`：

- `cuMemAlloc` 每 QID `MFLASHKV_HBM_BYTES`（按最大深度 2048 计算的 SQ+CQ+data，不是实际 depth）
- 队列区清零，data 区填 `0xa5`
- 导出 DMA-BUF FD（优先带 PCIe 映射标志，不支持则退回默认标志；仍然必须是这块 GPU 内存，不会换成 CPU 内存）
- `MFLASHKV_SET_HBM` 交给模块。模块把 buffer pin 住，分别挂到 SSD 和（PREPARE 时）NIC，要求 SSD 映射能拆成 4 KiB 对齐的 slot，且 SQ 区、CQ 区各自在 SSD DMA 空间连续
- 进程打印 `HBM READY` 后阻塞，直到 STOP 或 QUERY 失败。它是分配的所有者，不做每条 I/O
- I/O 队列要到该 QID 的 PREPARE 才 `create_io_queues`。创建超时或 admin completion 不匹配时，README 要求先 stop 再重建控制器，不要在同一控制器上继续建别的队列
- 关闭这个进程会触发 `target_release` → `target_stop`。STOP 失败则保留映射并打日志，CUDA 分配也不释放，循环重试 STOP

SSD、NIC、GPU 必须支持这条 PCIe peer DMA。论文里的 “storage-node GPU HBM staging” 对应的就是这个模式；发起端 GPU 仍通过 RNIC 访问这些 MR。

### 8.5 STOP 与交还操作系统

`target_ctl stop INDEX` → `target_stop`：

1. 每个 QID `transport_stop`：先拆 QP/MR 或 URMA segment，再动 SSD DMA。
2. 若控制器仍在跑：CC=0，等 RDY=0，`pci_clear_master`。等不到则 `pci_reset_function`。还要 `pci_wait_for_pending_transaction`。
3. 释放 HBM attachment、data chunk、队列、admin、BAR，`pci_disable_device`，`pci_dev_put`，`module_put`。

README 的操作顺序：发起端退出 → `stop 0` → STOP 成功后等 HBM 所有者退出 → `rmmod` → 重新绑定原生 NVMe 驱动 → 核对设备身份。STOP 失败时保持模块和仍在使用的内存，排除错误再试。复位不能撤销已经写进介质的块。

源码不支持设备热拔（文件头注释：controlled experiment）。

### 8.6 README 的安全规则（必须遵守）

这些不是风格建议，和实现是对得上的：

1. **接管前**卸载该控制器上所有命名空间的文件系统，关掉 swap，停掉其他 I/O。解绑原生驱动后，Linux 不再有这些命名空间的块设备。
2. **接管本身不格式化、不擦除**。只复位控制器并重建内存队列。只读会话结束后按上面的顺序交还，原先完好的分区和文件系统可以被重新发现。
3. **写会覆盖选定的块**。`write` 示例绕过文件系统，从 namespace 1 的起点按 4 KiB 计数。块里可以是文件内容、分区表或文件系统元数据。写坏元数据会使整个文件系统无法挂载。重新绑定驱动不能撤销写。写示例只用专用的、可以覆盖的离线 SSD。
4. 加载前在 SSD 主机上确认 `getconf PAGESIZE` 是 4096。核对 `SSD_BDF` 和 `SSD_SERIAL`。禁止原生驱动自动重新绑定。
5. Endpoint 文件含密钥，目录要私有。

本研读没有、也不应加载模块或运行 `write`。

### 8.7 仲裁

默认 `arbitration=rr`。`wrr` 时要求 `CAP` 支持 WRR，否则在复位控制器之前失败。`queue_priorities` 必须正好给出 `queue_count` 个值，且只能是 1（High）或 3（Low），不允许 Urgent。权重是有效命令信用 1..256，默认 High 16、Medium 1、Low 1。没有 Medium 队列，但 Medium 权重仍写入 feature。`arbitration_burst` 是 AB 编码 0..7，7 表示不限制。SQ 标志：RR 只有 PC 位；WRR 再把优先级放进 QPRIO。库的 API 不能按请求改优先级。论文里“写走低优先级队列”若要落地，需要在加载时用 WRR 建出不同优先级的 QID，再由应用把写 batch 放到那些 link 上。

## 9. 构建

顶层 `Makefile`：

| 目标 | 结果 |
|---|---|
| `make` / `make help` | 打印四条命令 |
| `make cuda` | `src/cuda`：静态库和两个示例 |
| `make ascend` 或 `make ascend950` | `src/ascend`：共享库和两个示例。`ascend950` 只是别名 |
| `make all` / `make examples` | 向 stderr 提示后 **退出码 2** |
| `make target TRANSPORT=verbs` | verbs 版 `mflashkv_target.ko` 和 `target_ctl` |
| `make target TRANSPORT=urma` | URMA 版模块和同一个 `target_ctl` |
| `make target-hbm` | verbs 模块 + `target_ctl` + `target_hbm` |
| `make clean` | 删除 `build/`。内核产物要在 `target/` 里 `make clean` |

### CUDA 发起端

文档要求：Linux x86-64、Hopper 或更新的 GPU、DOCA GPUNetIO 支持的 RoCEv2 网卡、C++17、CUDA Toolkit、DOCA 3.2 在 README 里写的是 **DOCA 3.4**、libibverbs 与 libmlx5 开发文件、GPU buffer 注册所需的 GPUDirect RDMA peer-memory。

`src/cuda/Makefile`：

- `CUDA` 默认 `/usr/local/cuda`，`DOCA` 默认 `/opt/mellanox/doca`
- `ARCH` 默认 `sm_90`。空格分隔的列表会为每个架构生成本地代码，并为**第一个**架构附加 PTX
- `DEPTH` 默认 2048，只能是 256、512、1024、2048。它变成 `-DMFLASHKV_IO_DEPTH`。每个 link 的运行深度仍是 endpoint 报告的深度，且必须 `<= DEPTH`
- 输出目录 `build/cuda/<arch>/d<DEPTH>/`，其中有 `libmflashkv_cuda.a`、`read`、`write`。多个 `ARCH` 时目录名用 `+` 连接
- 宿主 `g++ -std=c++17`，设备 `nvcc -std=c++17`，并定义 `DOCA_ALLOW_EXPERIMENTAL_API`
- 链接 `libdoca_verbs`、`libdoca_common`、`libibverbs`、`libmlx5`、`libcuda`、`libcudart`

调用方必须用同一个 `MFLASHKV_IO_DEPTH` 编译，否则 `LocalStorage` 和 `data_dma` 数组大小不一致。

### Ascend 发起端

文档要求：Linux AArch64、Ascend 950 AIV、UDMA、带 Bisheng 的 CANN、与已安装库匹配的 ACLSHMEM 源码和安装前缀、HCCP 头、libRA、liburma。README 写明用 CANN 9.2.0 和 hcomm 9.2.2 的 HCCP 头验证过。

构建前 `source` CANN 的 `set_env.sh`，并设置 `SHMEM_SRC`、`SHMEM_PREFIX`（默认 `$(SHMEM_SRC)/install/shmem`）、`HCCP_INCLUDE`（默认 `$(CANN)/include`）。`LD_LIBRARY_PATH` 要包含 shmem 的 lib。

`src/ascend/Makefile` 用 `bisheng -xasc --npu-arch=dav-3510`，宏 `ACLSHMEM_SOC_950`。头路径含 `$(CANN)/aarch64-linux/pkg_inc`，所以这份 Makefile 按 AArch64 CANN 布局写。产物在 `build/ascend/`：`libmflashkv_ascend.so`、`read`、`write`。链接 `-lshmem -lascendcl -lruntime -lra -lurma`，rpath `$ORIGIN`。

### 目标

`target/Makefile` 走内核 Kbuild，`KDIR` 默认 `/lib/modules/$(uname -r)/build`。

- verbs：默认 `OFED=/usr/src/ofa_kernel/default`。若该目录非空，加入 OFED 的 include 和 `Module.symvers`。README 说设 `OFED=`（空）则改用树内 verbs 头。
- urma：`-DMFLASHKV_TARGET_URMA`，对着正在运行的内核里的 UBCORE 和 UDMA 符号编译。
- `target_ctl` 是普通 gcc 程序，两种传输共用一份源码。
- `target_hbm` 链接 CUDA driver stub（`-lcuda`）。

模块参数里和构建正交、但容易配错的还有：`hca`、`gid_index`（verbs 必填，默认 -1 会导致加载失败）、`urma_eid`、`port`（默认 1）、`path_mtu`、`traffic_class`、`rd_atomic`、`ssd_hcas`（每盘一块 HCA，不能重复）、`hbm`。

## 10. 示例实际做了什么

两边都是 **一个 link、一个 4 KiB 块**，用来证明握手和一次传输，不是论文里的多层 miss batch。

### CUDA

`examples/cuda/common.hpp` 的 `Session::open`：

1. `create_context`（GPU、HCA、GID）
2. 读 `RUN_DIRECTORY/target.bin` 到 `LinkOptions.endpoint`。不设置 `first_block` / `block_count`，因此范围是整块 NS
3. `prepare_link`，把返回的 peer 写成 `peer.bin`，然后 `getchar` 等待
4. `activate_link`
5. `cudaMalloc` 一页并 `register_buffer`
6. 在 device 上放一份 `Input`：一条 `IoRequest{block_id, lkey}`、`count=1`、一个 `IoStatus`、一个 `IoBatch`

`read.cc` capture 读，同步后把页拷回，写成 `block.bin`。`write.cc` 要求输入文件恰好 4096 字节，先 H2D 再 capture 写。最后 `close_context`，再释放 stream 和调用者内存。

配合的目标命令在 README：`insmod ... queue_count=1 queue_depth=256`，`target_ctl prepare 0 1 target.bin`，发起端生成 peer 后 `target_ctl connect 0 1 peer.bin`。

### Ascend

`examples/ascend/block_io.hpp` 的 `run_block_io`：

- 参数：`RANK DEVICE BOOTSTRAP_URI ENDPOINT CPU_UDMA PHYSICAL_DEVICE NPU_EID BLOCK FILE`
- `aclInit`，`aclrtSetDevice(DEVICE)`，建 stream
- ACLSHMEM：2 个 PE，`local_mem_size` 16 MiB，`ACLSHMEM_DATA_OP_UDMA`，bootstrap 是 `tcp://ip:port`
- 两个 rank 都 `aclshmem_malloc` link storage 和 `BatchStorage`（描述符、一页、结果放在同一块 symmetric 内存）
- 只有 rank 0 调用 `open_link`、submit、finish、`aclrtSynchronizeStream`、`close_link`
- 失败时 `aclshmem_global_exit`，不在队列还可能持有页面时 `aclshmem_free`
- 读成功后把页写到 `FILE`；写要求 `FILE` 恰好一页

目标侧是 `TRANSPORT=urma`、`queue_depth=256`、`target_ctl prepare-urma`。没有第二步 connect。

## 11. 硬件与 SDK 约束

运行时真正检查或文档写明的限制：

| 约束 | 依据 |
|---|---|
| CUDA GPU 计算能力 major ≥ 9（Hopper 及更新） | `create_context` 里 `cudaDevAttrComputeCapabilityMajor`。Makefile 默认 `sm_90`，可以传更新的 `ARCH` |
| GPUDirect RDMA writes ordering 至少 flush 到 owner | `cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING)` |
| DOCA 3.4 GPUNetIO verbs，实验 API 宏打开 | README 与 `src/cuda/Makefile` |
| 发起端网卡是本机 RoCEv2，GID 由调用者指定 | `ContextOptions`。目标 GID 必须是 RoCE UDP encapsulation |
| 目标 HCA 驱动是 MLX5 | `ib_device_get_by_name(..., RDMA_DRIVER_MLX5)` |
| 小端 | `nvme.hpp` 的 `#error` |
| 主机页 4 KiB，NVMe MPSMIN=0，无 metadata / PI | `nvme_start` |
| 控制器 vendor 三种 ID，且当前没有驱动绑定 | `nvme_start` |
| 最多 8 个控制器、每控制器 160 个 I/O QP，深度四档 | `target_uapi.h` 与模块参数 |
| verbs DRAM 路径不支持 IOMMU 把 CPU 地址重映射成 vmalloc | `target/README.md` |
| HBM staging 需要 SSD、NIC、GPU 之间的 PCIe peer DMA，以及 GPU DMA-BUF | `hbm` 参数、`target_hbm.c` |
| Ascend 950 AIV，`dav-3510`，CANN/Bisheng，匹配的 ACLSHMEM，HCCP，libRA，liburma，内核 UBCORE | README、`src/ascend/Makefile` |
| Ascend 目标与发起端在同一台机器；CPU URMA 设备导出 segment；NPU 用源 EID | `ascend.hpp`、`link.cc`。没有跨机 RoCE 版 Ascend |
| Ascend 只用 DRAM、深度 256、单个 data chunk | `initialize_udma_link` |
| 热拔不支持 | `mflashkv_target.c` 文件头 |

论文评估环境（3 个 prefill 实例、16 个 decode rank、32 块跨 4 个节点的 SSD、队列深度 1024、RR）描述的是他们的服务部署，不是示例的默认参数。示例为了能在 `DEPTH=256` 下连上，把模块也设成 `queue_count=1 queue_depth=256`。

## 12. 若以后接到 vLLM 一类推理引擎

这里只记录集成时会碰到的边界，**没有实现 connector**。仓库里也搜不到 vLLM、LMCache、Mooncake 或 KV connector。

论文想要的用法是：某一层的 miss 列表已经在 device 内存里，issue kernel 直接读它，finish kernel 在消费注意力之前完成，中间的 GPU 计算不被 I/O 轮询占用，宿主也不必每层同步。这和 vLLM 的 piecewise CUDA graph / CUDA graph replay 是对得上的接口形状：`submit_batches` 与 `finish_batches` 是两次 stream 入队，count 和请求在 device 上，重放不必改 launch 参数。

现有库**没有**提供的，连接器必须自己做：

1. **选哪些块。** Lookahead 和 cache planner 不在仓库里。原样接上一个普通 vLLM 模型，只会得到“调用者已经算好的 4 KiB 读写”，不会得到论文里的 1.5 层预取窗口。没有这个窗口，SSD 延迟会落在注意力关键路径上。这是论文第 3、5 节的论点，不是这个库能藏住的。
2. **页大小。** 引擎只搬 4096 字节，PRP 固定一页。论文的 MiniMax-M4 把 16 个 token 的共享 KV（FP8，256 维）恰好放进 4 KiB。vLLM 常见的是按 head 分开的 paged KV，block 字节数通常不是 4096。需要打包、填充，或者一个逻辑块对应多次 4 KiB I/O。库不会做格式转换。
3. **地址空间是 namespace 1 的原始 LBA，不是文件。** 目标模块独占控制器并解绑内核驱动。不能把同一块盘同时交给文件系统上的 LMCache/磁盘 offload。写是 FUA 的裸写，没有日志、校验和或块分配器。块号由应用解释。
4. **按 link 分组。** 一个 batch 一次 launch 只能是读或写。一个 link 对应一个 NVMe QP 和一套 staging。论文的做法是按目标 SSD 分组，每 GPU 在每块盘上有专用 QP。vLLM 侧要决定 tensor 在哪块盘、哪个 QID，再填不同的 `IoBatch`。同一次 launch 里的多个 batch 会并行（每个一个 CTA/AIV），但它们在同一条 stream 上一起 submit、一起 finish。
5. **在飞上限。** 每波最多 `depth-1` 条命令。更深的请求由 finish kernel 继续发，调用者不用自己切波，但 finish 返回前后续波都做完，中间插不进计算。若希望每层只重叠第一波，请求数应不超过 `depth-1`，或者接受 finish 里同步地跑完剩余波。论文测量用深度 1024，并提到每 GPU–SSD 四个 QP、两批在飞；那是服务端调度，不是库内的流水。
6. **内存注册。** CUDA：整块 KV pool 可以 `register_buffer` 一次，每个请求带自己的地址和 lkey，一个 batch 可以跨多个 MR。必须打开 peer memory，并且是 Hopper+ 上通过 ordering 检查的 GPU。Ascend：每页来自 registered symmetric HBM，`lkey=0`，深度锁死 256，且 SSD 必须在本机。两条后端不能对同一个 `IoBatch` 混用。
7. **图和错误。** 入队返回 0 不是 I/O 成功。要等 stream，再看每个 `IoStatus`。只使用 `Success` 的读数据。CUDA 上 NIC 错误、坏 CQE、超时会粘住 `state.fault`，该 link 后续 I/O 都应停止，直到关闭并重建。Ascend 同样把 `fault` 留在 HBM 里，而且用过的队列必须整控制器重新初始化后才能再连。`-EOWNERDEAD` 要退出进程，不适合在 worker 里吞掉继续服务。
8. **写回。** 写和读共用协议，但写在命令发布前先把 payload 搬到 staging，并带 FUA。论文把写放在独立的低优先级队列，未满的尾块留在 HBM。模块的 WRR 能建这种队列，库没有“写队列”类型。连接器若在 decode 关键路径上用同一个 QP 写，会和预取抢深度。
9. **图内不能换 link、不能换注册。** 绝对地址不会被库跟踪。Graph 还在时不能 `unregister_buffer` 或 `close_link`。vLLM 若动态扩 KV cache，要在 graph 退役之后再改注册。
10. **部署拓扑。** CUDA 发起端和 SSD 主机可以是两台机器，靠 RoCEv2；HBM staging 在 SSD 那一侧的 GPU 上，不是推理 GPU 的 KV cache。Ascend 示例是同机 UDMA。vLLM 的 GPU worker 和这块盘的位置必须按所选后端来，不能假设两条路径可互换。
11. **安全。** 任何试验都要专用离线盘。加载模块等于从操作系统手里拿走控制器；写示例会从 NS 起点覆盖。不要对着有文件系统的系统盘做。

若只想先验证引擎能否在图里发一次读，现成的形状就是 `examples/cuda/common.hpp` 的 capture：device 上的 `IoBatch`，submit 后立刻 finish。生产连接器还要在两次 launch 之间插入真实的层计算，并把 miss 列表写成 `IoRequest` 数组而不是一个块号。

## 13. 示例与模块的操作顺序（便于以后对照）

CUDA，两台机器：

1. 发起端 `make -j cuda DEPTH=256`（默认还会编 `sm_90`）。
2. SSD 主机 `make target TRANSPORT=verbs`，确认页大小、BDF、序列号，解绑并阻止自动绑定。
3. `insmod` 时带上 `bdfs`、`serials`、`hca`、`gid_index`，示例还把 `queue_count=1 queue_depth=256`。不要用默认的 160 条队列，除非控制器和 `DEPTH` 都准备好了。
4. `target_ctl prepare 0 1 target.bin`，把文件拷到发起端运行目录。
5. 发起端运行 `read` 或 `write`。程序写出 `peer.bin` 并等待。
6. SSD 主机 `target_ctl connect 0 1 peer.bin`。
7. 发起端按 Enter。
8. 退出后 `target_ctl stop 0`，成功后再卸载模块并绑回原生驱动。

Ascend，同一台机器：

1. 准备 CANN、ACLSHMEM、HCCP，`make -j ascend`。
2. `make target TRANSPORT=urma`，`insmod` 使用 `hca=CPU_UDMA urma_eid=CPU_EID queue_count=1 queue_depth=256`。
3. `target_ctl prepare-urma 0 1 ENDPOINT`。
4. 两个 rank 用同一个空闲 bootstrap 端口和同一份 endpoint。`run_block` 先拉起 rank 1，再跑 rank 0。
5. 再使用该队列前，stop 并重新初始化目标，换新的 endpoint 文件。

HBM：`make target-hbm`，`hbm=1`，先跑 `target_hbm` 直到 `HBM READY`，再 prepare。STOP 失败时不要杀掉 HBM 进程来“释放”显存。

## 14. 不确定或容易看错的地方

- `activate_link` 不改变 QP 状态。RTS 发生在 `prepare_link`，目标侧 REG_MR 发生在 `connect`。顺序靠示例里的 Enter，不靠库强制。若在 connect 完成前就 submit，代码没有单独的错误码说明这件事。
- CUDA Fused 读把 CQ 读和 payload 读放进同一串 WQE，并可能在后续轮次重读仍为 `Pending` 的页。`API_IOLINK.md` 已警告目的缓冲区可能提前被写。正确性契约是：等 finish 依赖结束后只消费 `Success`。这里不再推断 NIC 与 SSD 之间更强的可见性。
- 发布 SQ 后的排序读，CUDA 是 8 字节（`uint64_t ordering_scratch`），Ascend 是 4 字节（`read_sq_word`）。论文第 7.2 节写的是 8 字节，与 CUDA 一致，与当前 Ascend 代码不一致。`d9abc9d` 改过 Ascend 的完成路径（按组取页），当前行为以 `queue_udma.cpp` 为准。
- `shm::UDMA_SQ_DEPTH_DEFAULT`、`UDMA_CQ_DEPTH_DEFAULT`、`UDMA_MAX_SQE_BB_NUM` 来自 ACLSHMEM 头，`UDMA_TID_SHIFT` 来自 `udma_abi.h`。仓库没有这些头，具体数值未在树内写死。
- vendor `0x1e3b` 和 `0x144d` 只以数字出现。不能从本仓库证明厂商名称。
- `rd_atomic` 的夹紧只在目标 `transport_connect`。模块加载不拒绝越界值。
- `target_exit` 不 STOP。这是靠引用计数把模块留住，还是存在一条卸载后控制器仍被复位过的窗口，源码没有另外说明。安全做法是 README 写的：先成功 STOP，再卸载。
- HBM endpoint 的 SQ/CQ/data MR 按 ABI 最大深度 2048 的字节数切，NVMe 队列的 `qsize` 仍是该 QID 的实际 depth。DRAM MR 则按实际 depth 分配。发起端只校验 region 字节数 **不少于** `depth * 条目大小`。
- Ascend device 侧 `regions[]` 只导入到 `MFLASHKV_URMA_DATA` 为止的一段 data。多 chunk 被 `data_chunks != 1` 直接拒绝，而不是逐 chunk 导入。
- UDMA WQE 里除完成位以外的标志位没有注释，不能当作稳定 ABI 来复刻。
- 论文第 8.5 节的微秒数和扩展效率没有在仓库里附带复现程序。那些数字不要当成这条示例路径的测量结果。
- 本环境没有核对代码能否用所述 SDK 编过。研读只基于源码和文档。

## 15. 符号速查

| 想确认的问题 | 先看 |
|---|---|
| 一个 batch 长什么样 | `mflashkv::IoBatch`，`include/mflashkv/batch.hpp` |
| 结果码 | `mflashkv::IoCode`；语义表在 `API_IOLINK.md` |
| 第一波多大 | `mflashkv::nvme::wave_size` |
| SLBA / FUA / CID | `mflashkv::nvme::fill_rw`、`advance_cid`、`kForceUnitAccess` |
| CUDA 谁发 kernel | `mflashkv::cuda::submit_batches`、`finish_batches`，`src/cuda/batch_kernels.cu` |
| CUDA 一条波怎么下发和收 | `detail::submit_wave`、`detail::finish_wave`，`src/cuda/batch.cuh` |
| RDMA WQE、doorbell、排序读 | `detail::prepare`、`publish_nvme_sq`、`enqueue`，`src/cuda/rdma.cuh` |
| 建 context / QP | `create_context`、`prepare_link`、`configure_nic`，`src/cuda/host.cc` |
| Ascend 建链 | `mflashkv::ascend::open_link`，`src/ascend/link.cc` |
| Ascend 协议 | `protocol::submit`、`publish`、`retire`、`finish`，`src/ascend/queue_protocol.hpp` |
| Ascend UDMA | `UdmaTransfers`，`udma_submit_kernel`，`src/ascend/queue_udma.cpp` |
| Endpoint 校验 | `detail::import_endpoint`；`initialize_udma_link` |
| 控制器复位与建队列 | `nvme_start`、`create_io_queues`、`admin_submit` |
| verbs MR 与 CONNECT | `transport_prepare`、`transport_connect`，`target/transport_verbs.h` |
| URMA 注册 | `transport_prepare`、`urma_prepare_ioctl`，`target/transport_urma.h` |
| 交还设备 | `target_stop`；用户命令 `target/target_ctl.c` |
| HBM 所有者 | `target/target_hbm.c`，`set_hbm` |
| 安全规则原文 | `README.md` 小节 “SSD access while the target module is active”；`target/README.md` |
