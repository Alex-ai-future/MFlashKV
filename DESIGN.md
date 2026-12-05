# IoLink transport design

One IoLink owns one NVMe I/O queue pair. The application groups requests by link and provides an array of `mflashkv::IoBatch` descriptors. On graph replay the accelerator reads each link's count from device memory. It can change the work on each link without changing the graph.

## Batch execution

1. **Submit.** A device worker reads the count and issues up to `depth - 1` commands. Zero leaves the queue idle. For writes it transfers the payload to the target slots before publishing the NVMe submission queue (SQ) entries and ringing the SSD doorbell. The link keeps the state needed by finish.
2. **Execute on the SSD.** The controller fetches commands, transfers data through the target slots and posts NVMe completion queue entries (CQEs). Independent work can overlap the first wave.
3. **Finish.** The worker matches completions to requests by command ID, advances the completion queue (CQ) and issues further waves on the same link. A failed wave stops later waves on that link. Request results from earlier waves and other links remain available.
4. **Consume.** Once the finish dependency completes, `results[i]` describes `items[i]`. A successful read covers the entire 4 KiB destination page. The caller orders overlapping destinations and supplies distinct target blocks for writes.

The shared [batch descriptors](include/mflashkv/batch.hpp) and [NVMe command and ring helpers](include/mflashkv/nvme.hpp) have no SDK dependency. The [Linux target](target/mflashkv_target.c) shares controller discovery, NVMe queue creation, DMA slot ownership and shutdown. Each backend implements its own transport ordering and completion handling.

## Backend resources

| | CUDA / RoCEv2 | Ascend AIV / UDMA |
|---|---|---|
| Host ownership | `cuda::IoContext` owns a verbs protection domain and tracks registrations and links. Serialize host operations on one context. | `ascend::IoLink` owns the HCCP/URMA connection and borrows aligned link storage in caller-owned symmetric HBM. |
| Device execution | One warp per link on a CUDA stream | One AIV worker per link on an ACL stream |
| Request memory | Address and local key from a GPU memory registration in the same context | Address in registered symmetric HBM, `lkey = 0` |
| Target memory | Verbs MRs for DRAM or HBM on the SSD host | UBCORE segments for DRAM on the same host as the NPU |
| Read completion | Fused CQ and payload reads, or CQ-first Pipelined reads | CQ-first reads, followed by one payload transfer per successful command |

In both cases, a transport completion reports the outcome of a data transfer. The NVMe CQE reports the outcome of the storage command. The application keeps the link exclusive and its referenced memory alive through finish. [API and cleanup](API_IOLINK.md)

## CUDA / RoCEv2

A local RC queue pair and its CQ belong to one link. The endpoint supplies addresses and remote keys for the NIC, plus DMA addresses for the SSD, which can map the same pages at different addresses.

```mermaid
flowchart LR
    App["Application GPU memory"] <--> NIC["Local NIC"]
    GPU["GPU warp"] -->|Post WQEs and ring doorbell| NIC
    NIC <-->|RoCEv2| RNIC["Remote NIC"]
    RNIC <-->|RDMA| Slots["Remote NVMe SQ, CQ and data slots"]
    RNIC -->|Write NVMe doorbell| SSD["NVMe controller"]
    SSD <-->|PCIe DMA| Slots
```

The context can share registrations across links. Each RDMA segment uses its request's address and key. A contiguous write can combine pages when the addresses are adjacent and use the same key. One warp saves the wave size, starting CID, direction and deadline on submit. Finish matches CQEs, advances the CQ head and reuses the slots for subsequent waves.

## Ascend AIV / UDMA

`ascend::open_link` uses the exported QID to set up a dedicated HCCP SQ/CQ and a route to the CPU URMA endpoint. The export supplies namespace geometry, per-slot SSD DMA addresses and segment credentials for both NVMe queues, the data slots and the doorbells.

```mermaid
flowchart LR
    AIV["AIV worker"] -->|Post WQEs and ring doorbell| UDMA["NPU UDMA queue"]
    HBM["Symmetric HBM pages"] <--> UDMA
    UDMA <--> CPU["Local CPU URMA endpoint"]
    CPU <--> Slots["NVMe SQ, CQ and data slots in DRAM"]
    CPU -->|Write NVMe doorbell| SSD["NVMe controller"]
    SSD <-->|PCIe DMA| Slots
```

The AIV completes each UDMA transfer locally. It publishes write payloads before the commands, then reads back an SQ word before ringing the SQ doorbell. Finish polls the NVMe CQ phase and matches the CID to a request. For a successful read it fetches the page before publishing `Success`. The CQ head update releases the slots for the next wave.

## Failures and cleanup

An NVMe command error is recorded on its request. A transport error, invalid CQE or timeout can leave DMA outstanding. Stop using the faulted link and retain the referenced memory. On CUDA, `cuda::close_context` isolates the NIC queues. On Ascend, `ascend::close_link` releases the HCCP and CPU URMA resources. On either backend, `kProcessExitRequired` means to retain the affected memory until process exit. Stop the SSD target separately. [Host cleanup contracts](API_IOLINK.md)

## Source map

| Topic | CUDA / RoCEv2 | Ascend AIV / UDMA |
|---|---|---|
| Host API and connection | [API](include/mflashkv/cuda.hpp), [host setup](src/cuda/host.cc) | [API](include/mflashkv/ascend.hpp), [host setup](src/ascend/link.cc) |
| Link state and queues | [Link layout](include/mflashkv/cuda_link.hpp), [NIC queue](src/cuda/rdma_queue.hpp) | [NVMe queue state](src/ascend/queue.hpp), [UDMA endpoint](src/ascend/udma.hpp) |
| Submit and finish | [Kernel entry points](src/cuda/batch_kernels.cu), [wave completion](src/cuda/batch.cuh), [RDMA operations](src/cuda/rdma.cuh) | [Kernel entry points and UDMA operations](src/ascend/queue_udma.cpp), [wave protocol](src/ascend/queue_protocol.hpp) |
| SSD target | [Verbs endpoint](include/mflashkv/target_uapi.h), [registration](target/transport_verbs.h), [HBM owner](target/target_hbm.c) | [URMA endpoint](include/mflashkv/urma_uapi.h), [registration](target/transport_urma.h) |

## Transport ordering

### CUDA RDMA ordering

`publish_nvme_sq` in [rdma.cuh](src/cuda/rdma.cuh) posts the following work requests in order on one link.

```text
[Write payload, for writes only] -> Write NVMe SQ (twice on wrap)
                                -> Read 8 bytes from SQ -> FENCE + Write SQ doorbell
```

The short Read lands in a private `ordering_scratch` field. Its completion establishes ordering, so the GPU does not compare its value. The NIC fence holds the doorbell Write until that Read completes. The issue kernel checks queue space before posting I/O and rejects a wave that does not fit. On success it posts the chain and returns without polling for a NIC completion or waiting on the network. Only errors generate CQEs for this chain. The last WQE of the first finish read chain requests a success CQE, which allows the GPU to reclaim the preceding WQEs and observe transport errors.

The initiator creates the queue pair through DOCA verbs and uses ordinary doorbell records. With `GPU_SM_DB`, the GPU publishes work queue entries (WQEs), updates the local send doorbell record and rings the NIC doorbell. A fenced RDMA Write updates the remote NVMe SQ doorbell. The NIC SQ and CQ each have `kRnicRing = max(128, kQueueDepth)` entries to accommodate submission and the first finish chain at maximum depth. A scatter Write uses up to 16 data segments per WQE.

One warp drives each link through the four steps of Fused completion.

1. Read `N` outstanding NVMe CQ entries starting at the current head. One RDMA Read covers a contiguous range. If the range wraps, two Reads copy the tail and start of the ring into a contiguous local snapshot of exactly `N × 16` bytes. Writes use the same CQ snapshot procedure.
2. Find the first and last pending request indices and fetch their inclusive range of data slots. This also rereads completed slots between them. CIDs map completions to request indices independently of the CQ head. On the first pass, every request is pending, so the range covers the wave. Each WQE takes up to 16 scatter/gather elements and transfers contiguous remote slots into caller-supplied local pages, which may be discontiguous. A NIC fence on the first payload Read orders it after the CQ snapshot so a fresh CQE cannot be paired with stale payload. Subsequent payload Reads need no additional fence. One NIC doorbell submits the CQ and payload WQEs, and the last payload WQE requests a success CQE.
3. Once the chain completes and the data is visible, the GPU processes the valid prefix of the CQ snapshot, checking the phase, CID and NVMe status. The corresponding pages have arrived, so it can publish `Success` or record `NvmeError`. Other requests stay `Pending`. Each retry reads the outstanding CQ range and the data slots spanning the remaining pending requests. Slots remain allocated throughout the wave, allowing completed slots to be reread. The caller waits for finish before consuming or reusing output pages.
4. Once all CQEs for the wave have arrived, post the CQ head Write. The next wave normally reclaims this WQE. If all requests returned NVMe errors or outstanding WQE basic blocks (WQEBBs) have reached NIC queue capacity, request a CQE for the Write and wait for completion.

One NIC submission can contain multiple RDMA Reads. The NIC enforces the CQ-to-payload dependency, so the GPU can post both ahead of time. The Reads can start at different times on the network.

Before issuing any I/O, the issue kernel accounts for outstanding work, SQ publication, the first CQ snapshot and the payload transfers grouped by scatter/gather elements. Both CQ and data ranges on Fused retries fit within the first pass's reservation. Pipelined completion parses the CQ first, then sizes each window of successful pages to the available WQEBBs.

When the local NIC supports `OOO_RW` on an RC queue pair, the initiator enables out-of-order packet placement. Otherwise it uses the default queue pair ordering. In either case, the GPU consumes data after the complete RDMA operation, and the target memory regions must preserve PCIe write ordering. [NVIDIA DOCA out-of-order placement](https://networking-docs.nvidia.com/doca/archive/3-4-0/out-of-order)

Disable relaxed ordering on target memory regions. With HBM, the platform must provide peer-DMA visibility. The short RDMA Read and NIC fence establish ordering on the remote PCIe path. The local GPU release fence publishes local commands, data and WQEs. Remote completion depends on the remote ordering step.

### Ascend UDMA ordering

The AIV posts one 64-byte WQE for each UDMA transfer. It cleans and invalidates the local operand and the WQE cache lines, updates the queue head and rings the UDMA SQ doorbell. Each WQE requests a transport completion. The AIV refreshes the CQE cache line while polling its owner bit, acknowledges a successful completion and refreshes any read destination before consuming it. [UDMA operations](src/ascend/queue_udma.cpp)

To publish a wave, the AIV writes the payloads for writes, copies the staged NVMe commands to the SQ (in two pieces on wrap), then reads back a word from the last SQ entry before ringing the NVMe SQ doorbell. To retire a wave, it reads each NVMe CQE, checks its phase, queue ID, SQ head and CID, and fetches a successful read's page before marking the request complete. After retiring the wave it writes the new CQ head. If the update fails, the link faults even if individual results were already recorded. [NVMe wave protocol](src/ascend/queue_protocol.hpp)
