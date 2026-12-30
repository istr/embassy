//! Device mode on the core's internal buffer DMA.
//!
//! The core moves every packet between its FIFOs and RAM on its own: the CPU does not copy packets
//! through the FIFOs, and the software does not handle the RX FIFO status at all. Use this driver
//! on cores with internal DMA (GHWCFG2.OTG_ARCH = 2). Descriptor DMA is not used.
//!
//! Differences from the slave-mode driver in the crate root:
//!
//! - Each endpoint has one DMA buffer per direction, of one max-size packet, taken from the buffer
//!   given to [`Driver::new`]. Transfers move one packet at a time through it.
//! - An isochronous endpoint can become a stream ([`Endpoint::into_iso_stream`]). The interrupt
//!   handler then receives straight into a ring of packets and arms the endpoint again at once
//!   (OUT), or sends from a ring and arms the next packet at once (IN). No task runs per packet;
//!   the application drains or fills the ring at its own pace.
//! - The stop of an endpoint, the stop of an IN transfer and the requeue of an isochronous IN
//!   packet that the host did not collect run on the core's interrupts: NAK effective, endpoint
//!   disabled, global OUT NAK effective. No code waits on a register in a loop, apart from the
//!   short FIFO flush.
//!
//! EP0 follows the rules of the core in buffer DMA mode, as Zephyr's `udc_dwc2` driver applies them
//! on the same core: EP0 OUT is armed whenever a SETUP can come, so that the core has a place to
//! store it; CNAK is set on EP0 OUT only for a data or status stage; a SETUP is read 8 bytes before
//! the DMA address that the core left behind; STSPHSRX clears the NAK of EP0 IN.

use core::cell::UnsafeCell;
use core::future::{Future, poll_fn};
use core::marker::PhantomData;
use core::pin::pin;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU16, AtomicU32, Ordering};
use core::task::{Context, Poll};

use embassy_sync::blocking_mutex::raw::CriticalSectionRawMutex;
use embassy_sync::waitqueue::AtomicWaker;
use embassy_usb_driver::{
    Direction, EndpointAddress, EndpointAllocError, EndpointDisabledError, EndpointError, EndpointInfo,
    EndpointInterval, EndpointType, Event, Speed, Unsupported,
};

use crate::otg_v1::{Otg, regs, vals};
use crate::{Config, Dir, EndpointData, In, Out, PhyType, SharedRawMutex, ep0_mpsiz, frame_mask, to_eptyp};

/// `out_len`: no packet in the DMA buffer.
const NO_LEN: u16 = u16::MAX;
/// `gonak_ep`: no OUT endpoint is being stopped.
const NO_EP: u8 = u8::MAX;
/// `armed_slot`: the armed packet is not in a ring slot.
const NO_SLOT: u32 = u32::MAX;
/// `threshold`: nobody waits for a fill level; the interrupt handler wakes nobody per packet.
const NO_WAKE: u32 = u32::MAX;
/// A frame number that is not known. DSTS.FNSOF has 14 bits.
const NO_FRAME: u16 = u16::MAX;
/// Iterations of the few waits that remain: the FIFO flushes and the stop of a stale transfer
/// at a bus reset.
const SPIN_LIMIT: u32 = 100_000;
/// The SETUP packets that EP0 OUT takes back to back; the core stores each 8 bytes after the last.
const SETUP_COUNT: u8 = 3;

/// `in_seq`: no stop sequence on the IN endpoint.
const SEQ_IDLE: u8 = 0;
/// NAK, then disable, then arm the same packet for the next frame.
const SEQ_REQUEUE: u8 = 1;
/// NAK, then disable, then flush the FIFO.
const SEQ_DISABLE: u8 = 2;
/// The disable is complete.
const SEQ_DONE: u8 = 3;

/// `gonak_state`: no OUT endpoint is being stopped.
const GONAK_IDLE: u8 = 0;
/// SGONAK is set; waiting for the global OUT NAK to become effective.
const GONAK_WAIT: u8 = 1;
/// EPDIS is set; waiting for EPDISD.
const GONAK_EPDIS: u8 = 2;
/// The OUT endpoint is stopped and the global OUT NAK cleared.
const GONAK_DONE: u8 = 3;

/// Waits until `cond` is true, for at most [`SPIN_LIMIT`] iterations.
fn spin_until(mut cond: impl FnMut() -> bool) -> bool {
    for _ in 0..SPIN_LIMIT {
        if cond() {
            return true;
        }
    }
    false
}

fn flush_tx_fifo(r: Otg, txfnum: u8) {
    r.grstctl().write(|w| {
        w.set_txfflsh(true);
        w.set_txfnum(txfnum);
    });
    if !spin_until(|| !r.grstctl().read().txfflsh()) {
        warn!("flush of tx fifo {} timed out", txfnum);
    }
}

fn flush_rx_fifo(r: Otg) {
    r.grstctl().write(|w| w.set_rxfflsh(true));
    if !spin_until(|| !r.grstctl().read().rxfflsh()) {
        warn!("flush of the rx fifo timed out");
    }
}

fn high_speed(r: Otg) -> bool {
    r.dsts().read().enumspd() == vals::Dspd::HIGH_SPEED
}

/// The frame in which the core handled a packet armed for a frame of parity `odd`, given the frame
/// number read after it. The handler runs in that frame or in the next one.
fn event_frame(now: u16, odd: bool, mask: u16) -> u16 {
    if (now & 1 == 1) == odd {
        now
    } else {
        now.wrapping_sub(1) & mask
    }
}

/// Whether `frame` has passed. A packet is armed at most `interval` frames ahead, so a frame further
/// ahead than that is one that passed, for example during a suspend.
fn frame_passed(frame: u16, now: u16, interval: u16, mask: u16) -> bool {
    frame.wrapping_sub(now) & mask > interval
}

fn set_out_parity(w: &mut regs::Doepctl, frame: u16) {
    if frame & 1 == 1 {
        w.set_soddfrm(true);
    } else {
        w.set_sd0pid_sevnfrm(true);
    }
}

fn set_in_parity(w: &mut regs::Diepctl, frame: u16) {
    if frame & 1 == 1 {
        w.set_soddfrm_sd1pid(true);
    } else {
        w.set_sd0pid_sevnfrm(true);
    }
}

fn bump(counter: &AtomicU32, n: u32) {
    counter.store(counter.load(Ordering::Relaxed).wrapping_add(n), Ordering::Relaxed);
}

/// A bus reset or suspend is pending. Bus::poll handles it; a stop sequence gives up.
fn bus_event_pending(r: Otg) -> bool {
    let ints = r.gintsts().read();
    ints.usbrst() || ints.usbsusp()
}

// ---------------------------------------------------------------------------------------------
// Isochronous streams

/// What an isochronous IN stream sends when its ring is empty.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub enum Underrun {
    /// The last packet again. The ring keeps it until a newer one is queued. For a feedback
    /// endpoint, which repeats its value until the rate changes.
    Repeat,
    /// The given number of zero bytes.
    Silence(u16),
    /// A zero-length packet.
    Zlp,
}

impl Underrun {
    fn code(self) -> u8 {
        match self {
            Underrun::Repeat => 0,
            Underrun::Silence(_) => 1,
            Underrun::Zlp => 2,
        }
    }
}

/// Counters of an isochronous stream since the host last enabled it.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub struct StreamCounters {
    /// Packets received into the ring (OUT) or sent from it (IN).
    pub packets: u32,
    /// OUT: packets dropped because the ring was full.
    pub dropped: u32,
    /// IN: packets sent by [`Underrun`] because the ring was empty.
    pub underruns: u32,
    /// Re-arms that came when the frame of the next packet had already begun. OUT: the next packet
    /// can be lost. IN: the next packet goes one frame later.
    pub late: u32,
    /// OUT: packets missing between two received packets, from their frame numbers.
    pub gaps: u32,
    /// OUT: frames in which the armed endpoint got no packet, after the first packet. IN: packets
    /// the host did not collect in their frame, armed again for a later frame.
    pub missed: u32,
}

/// The part of an [`IsoRing`] that the interrupt handler uses.
struct StreamCore {
    /// Packets written into the ring: by the interrupt handler (OUT) or the application (IN).
    head: AtomicU32,
    /// Packets taken out of the ring: by the application (OUT) or the interrupt handler (IN).
    tail: AtomicU32,
    /// Slot count minus one; the slot count is a power of two.
    mask: AtomicU32,
    /// Slot size in words.
    words: AtomicU32,
    slots: AtomicPtr<u32>,
    spare: AtomicPtr<u32>,
    lens: AtomicPtr<AtomicU16>,
    frames: AtomicPtr<AtomicU16>,
    /// The endpoint streams. Cleared when the host disables it.
    active: AtomicBool,
    underrun: AtomicU8,
    silence_len: AtomicU16,
    /// Service interval in microframes (high speed) and frames (full speed), from the endpoint.
    interval_hs: AtomicU16,
    interval_fs: AtomicU16,
    /// Service interval in (micro)frames at the speed of the bus, set when the stream starts.
    interval: AtomicU16,
    /// The slot of the armed packet, or [`NO_SLOT`].
    armed_slot: AtomicU32,
    /// OUT: XFRSIZ of the armed transfer.
    armed_xfrsiz: AtomicU16,
    /// OUT: the frame of the last received packet, or [`NO_FRAME`].
    last_frame: AtomicU16,
    /// Wake the application when this many packets (OUT) or free slots (IN) are there; [`NO_WAKE`]
    /// while it does not wait.
    threshold: AtomicU32,
    waker: AtomicWaker,
    packets: AtomicU32,
    dropped: AtomicU32,
    underruns: AtomicU32,
    late: AtomicU32,
    gaps: AtomicU32,
    missed: AtomicU32,
}

impl StreamCore {
    const fn new() -> Self {
        Self {
            head: AtomicU32::new(0),
            tail: AtomicU32::new(0),
            mask: AtomicU32::new(0),
            words: AtomicU32::new(0),
            slots: AtomicPtr::new(core::ptr::null_mut()),
            spare: AtomicPtr::new(core::ptr::null_mut()),
            lens: AtomicPtr::new(core::ptr::null_mut()),
            frames: AtomicPtr::new(core::ptr::null_mut()),
            active: AtomicBool::new(false),
            underrun: AtomicU8::new(0),
            silence_len: AtomicU16::new(0),
            interval_hs: AtomicU16::new(1),
            interval_fs: AtomicU16::new(1),
            interval: AtomicU16::new(1),
            armed_slot: AtomicU32::new(NO_SLOT),
            armed_xfrsiz: AtomicU16::new(0),
            last_frame: AtomicU16::new(NO_FRAME),
            threshold: AtomicU32::new(NO_WAKE),
            waker: AtomicWaker::new(),
            packets: AtomicU32::new(0),
            dropped: AtomicU32::new(0),
            underruns: AtomicU32::new(0),
            late: AtomicU32::new(0),
            gaps: AtomicU32::new(0),
            missed: AtomicU32::new(0),
        }
    }

    fn slot_count(&self) -> u32 {
        self.mask.load(Ordering::Relaxed) + 1
    }

    fn slot_ptr(&self, slot: u32) -> *mut u32 {
        let words = self.words.load(Ordering::Relaxed) as usize;
        // SAFETY: `slot` is below the slot count; `bind` set the pointer to the slots.
        unsafe { self.slots.load(Ordering::Relaxed).add(slot as usize * words) }
    }

    fn slot_bytes(&self) -> usize {
        self.words.load(Ordering::Relaxed) as usize * 4
    }

    fn len_cell(&self, slot: u32) -> &AtomicU16 {
        // SAFETY: as `slot_ptr`.
        unsafe { &*self.lens.load(Ordering::Relaxed).add(slot as usize) }
    }

    fn frame_cell(&self, slot: u32) -> &AtomicU16 {
        // SAFETY: as `slot_ptr`.
        unsafe { &*self.frames.load(Ordering::Relaxed).add(slot as usize) }
    }

    fn fill(&self) -> u32 {
        self.head
            .load(Ordering::Acquire)
            .wrapping_sub(self.tail.load(Ordering::Acquire))
    }

    fn underrun(&self) -> Underrun {
        match self.underrun.load(Ordering::Relaxed) {
            0 => Underrun::Repeat,
            1 => Underrun::Silence(self.silence_len.load(Ordering::Relaxed)),
            _ => Underrun::Zlp,
        }
    }

    /// Prepares the stream for the host enabling the endpoint at the given speed.
    fn start(&self, high_speed: bool, mask: u16) {
        let interval = if high_speed {
            self.interval_hs.load(Ordering::Relaxed)
        } else {
            self.interval_fs.load(Ordering::Relaxed)
        };
        self.interval.store(interval.clamp(1, mask / 2 + 1), Ordering::Relaxed);
        self.armed_slot.store(NO_SLOT, Ordering::Relaxed);
        self.last_frame.store(NO_FRAME, Ordering::Relaxed);
        for c in [
            &self.packets,
            &self.dropped,
            &self.underruns,
            &self.late,
            &self.gaps,
            &self.missed,
        ] {
            c.store(0, Ordering::Relaxed);
        }
    }

    /// IN: drops the packets still queued from before the host enabled the endpoint. The application
    /// goes on queueing between the host's last poll and the disable, so up to a whole ring of them
    /// would go out at the head of the next stream. With [`Underrun::Repeat`] the last packet is a
    /// standing value, and stays.
    ///
    /// Call it while the endpoint has no armed packet.
    fn drop_stale(&self) {
        if self.underrun() != Underrun::Repeat {
            self.tail.store(self.head.load(Ordering::Acquire), Ordering::Release);
        }
    }

    fn counters(&self) -> StreamCounters {
        StreamCounters {
            packets: self.packets.load(Ordering::Relaxed),
            dropped: self.dropped.load(Ordering::Relaxed),
            underruns: self.underruns.load(Ordering::Relaxed),
            late: self.late.load(Ordering::Relaxed),
            gaps: self.gaps.load(Ordering::Relaxed),
            missed: self.missed.load(Ordering::Relaxed),
        }
    }
}

/// The number of words an [`IsoRing`] slot needs for packets of `max_packet_size` bytes.
pub const fn iso_ring_words(max_packet_size: usize) -> usize {
    max_packet_size.div_ceil(4)
}

/// Storage of an isochronous stream: `N` packets of up to `WORDS` words each. `N` must be a power
/// of two, and at least 2. Place it in a `static`; see [`Endpoint::into_iso_stream`].
#[repr(C)]
pub struct IsoRing<const N: usize, const WORDS: usize> {
    core: StreamCore,
    lens: [AtomicU16; N],
    frames: [AtomicU16; N],
    slots: UnsafeCell<[[u32; WORDS]; N]>,
    /// The packet of [`Underrun::Silence`] (IN), or where a packet goes when the ring is full (OUT).
    spare: UnsafeCell<[u32; WORDS]>,
}

// SAFETY: the slots are shared by the head and tail indexes: a slot is written only by the side
// that owns it at that moment, see `StreamCore`.
unsafe impl<const N: usize, const WORDS: usize> Sync for IsoRing<N, WORDS> {}

impl<const N: usize, const WORDS: usize> IsoRing<N, WORDS> {
    /// An empty ring.
    pub const fn new() -> Self {
        Self {
            core: StreamCore::new(),
            lens: [const { AtomicU16::new(0) }; N],
            frames: [const { AtomicU16::new(0) }; N],
            slots: UnsafeCell::new([[0; WORDS]; N]),
            spare: UnsafeCell::new([0; WORDS]),
        }
    }

    fn bind(
        &'static self,
        interval: EndpointInterval,
        max_packet_size: u16,
        underrun: Underrun,
    ) -> &'static StreamCore {
        assert!(
            N >= 2 && N.is_power_of_two(),
            "the slot count of an IsoRing must be a power of two"
        );
        assert!(
            WORDS * 4 >= usize::from(max_packet_size),
            "the slots of the IsoRing are smaller than the endpoint's packets"
        );
        if let Underrun::Silence(len) = underrun {
            assert!(usize::from(len) <= WORDS * 4, "the silence is longer than a slot");
        }
        let c = &self.core;
        c.head.store(0, Ordering::Relaxed);
        c.tail.store(0, Ordering::Relaxed);
        c.mask.store(N as u32 - 1, Ordering::Relaxed);
        c.words.store(WORDS as u32, Ordering::Relaxed);
        c.slots.store(self.slots.get() as *mut u32, Ordering::Relaxed);
        c.spare.store(self.spare.get() as *mut u32, Ordering::Relaxed);
        c.lens.store(self.lens.as_ptr() as *mut AtomicU16, Ordering::Relaxed);
        c.frames
            .store(self.frames.as_ptr() as *mut AtomicU16, Ordering::Relaxed);
        c.underrun.store(underrun.code(), Ordering::Relaxed);
        c.silence_len.store(
            if let Underrun::Silence(len) = underrun { len } else { 0 },
            Ordering::Relaxed,
        );
        c.interval_hs
            .store(interval.microframes().clamp(1, 0x8000) as u16, Ordering::Relaxed);
        c.interval_fs
            .store(interval.frames().clamp(1, 0x8000) as u16, Ordering::Relaxed);
        c.threshold.store(NO_WAKE, Ordering::Relaxed);
        c.active.store(false, Ordering::Release);
        c
    }
}

impl<const N: usize, const WORDS: usize> Default for IsoRing<N, WORDS> {
    fn default() -> Self {
        Self::new()
    }
}

/// The receiving side of an isochronous OUT endpoint. The interrupt handler fills the ring.
pub struct IsoOutStream<'d> {
    core: &'static StreamCore,
    ep: &'d EpState,
}

impl IsoOutStream<'_> {
    /// Whether the host has enabled the endpoint (selected its alternate setting).
    pub fn is_enabled(&self) -> bool {
        self.ep.out_enabled.load(Ordering::Acquire)
    }

    /// Waits until the host enables the endpoint.
    pub async fn wait_enabled(&mut self) {
        let (core, ep) = (self.core, self.ep);
        poll_fn(|cx| {
            core.waker.register(cx.waker());
            if ep.out_enabled.load(Ordering::Acquire) {
                Poll::Ready(())
            } else {
                Poll::Pending
            }
        })
        .await
    }

    /// Packets in the ring.
    pub fn available(&self) -> usize {
        self.core.fill() as usize
    }

    /// Takes the oldest packet: calls `f` with its bytes and the frame it arrived in.
    pub fn recv<R>(&mut self, f: impl FnOnce(&[u8], u16) -> R) -> Option<R> {
        let c = self.core;
        let tail = c.tail.load(Ordering::Relaxed);
        if c.head.load(Ordering::Acquire) == tail {
            return None;
        }
        let slot = tail & c.mask.load(Ordering::Relaxed);
        let len = usize::from(c.len_cell(slot).load(Ordering::Relaxed)).min(c.slot_bytes());
        let frame = c.frame_cell(slot).load(Ordering::Relaxed);
        // SAFETY: the slot belongs to this side until `tail` moves past it.
        let data = unsafe { core::slice::from_raw_parts(c.slot_ptr(slot) as *const u8, len) };
        let r = f(data, frame);
        c.tail.store(tail.wrapping_add(1), Ordering::Release);
        Some(r)
    }

    /// Waits until at least `n` packets are in the ring. Fails when the host disables the endpoint.
    pub async fn wait_available(&mut self, n: usize) -> Result<(), EndpointDisabledError> {
        let (core, ep) = (self.core, self.ep);
        core.threshold.store(n.max(1) as u32, Ordering::Relaxed);
        let result = poll_fn(|cx| {
            core.waker.register(cx.waker());
            if core.fill() as usize >= n {
                Poll::Ready(Ok(()))
            } else if !ep.out_enabled.load(Ordering::Acquire) {
                Poll::Ready(Err(EndpointDisabledError))
            } else {
                Poll::Pending
            }
        })
        .await;
        core.threshold.store(NO_WAKE, Ordering::Relaxed);
        result
    }

    /// Drops every packet in the ring.
    pub fn clear(&mut self) {
        let c = self.core;
        c.tail.store(c.head.load(Ordering::Acquire), Ordering::Release);
    }

    /// The counters since the host last enabled the endpoint.
    pub fn counters(&self) -> StreamCounters {
        self.core.counters()
    }
}

/// The sending side of an isochronous IN endpoint. The interrupt handler empties the ring.
pub struct IsoInStream<'d> {
    core: &'static StreamCore,
    ep: &'d EpState,
}

impl IsoInStream<'_> {
    /// Whether the host has enabled the endpoint (selected its alternate setting).
    pub fn is_enabled(&self) -> bool {
        self.ep.in_enabled.load(Ordering::Acquire)
    }

    /// Waits until the host enables the endpoint.
    pub async fn wait_enabled(&mut self) {
        let (core, ep) = (self.core, self.ep);
        poll_fn(|cx| {
            core.waker.register(cx.waker());
            if ep.in_enabled.load(Ordering::Acquire) {
                Poll::Ready(())
            } else {
                Poll::Pending
            }
        })
        .await
    }

    /// Free slots in the ring.
    pub fn free(&self) -> usize {
        (self.core.slot_count() - self.core.fill()) as usize
    }

    /// Queues a packet: `f` fills the slot and returns the packet length. Returns false if the
    /// ring is full.
    pub fn send(&mut self, f: impl FnOnce(&mut [u8]) -> usize) -> bool {
        let c = self.core;
        let head = c.head.load(Ordering::Relaxed);
        if head.wrapping_sub(c.tail.load(Ordering::Acquire)) >= c.slot_count() {
            return false;
        }
        let slot = head & c.mask.load(Ordering::Relaxed);
        // SAFETY: the slot belongs to this side until `head` moves past it.
        let buf = unsafe { core::slice::from_raw_parts_mut(c.slot_ptr(slot) as *mut u8, c.slot_bytes()) };
        let len = f(buf).min(c.slot_bytes());
        c.len_cell(slot).store(len as u16, Ordering::Relaxed);
        c.head.store(head.wrapping_add(1), Ordering::Release);
        true
    }

    /// Waits until at least `n` slots are free. Fails when the host disables the endpoint.
    pub async fn wait_free(&mut self, n: usize) -> Result<(), EndpointDisabledError> {
        let (core, ep) = (self.core, self.ep);
        core.threshold.store(n.max(1) as u32, Ordering::Relaxed);
        let result = poll_fn(|cx| {
            core.waker.register(cx.waker());
            if (core.slot_count() - core.fill()) as usize >= n {
                Poll::Ready(Ok(()))
            } else if !ep.in_enabled.load(Ordering::Acquire) {
                Poll::Ready(Err(EndpointDisabledError))
            } else {
                Poll::Pending
            }
        })
        .await;
        core.threshold.store(NO_WAKE, Ordering::Relaxed);
        result
    }

    /// The counters since the host last enabled the endpoint.
    pub fn counters(&self) -> StreamCounters {
        self.core.counters()
    }
}

impl<'d> IsoInStream<'d> {
    /// A handle that watches this stream from elsewhere, see [`StreamMonitor`].
    pub fn monitor(&self) -> StreamMonitor<'d> {
        let ep: &'d EpState = self.ep;
        StreamMonitor {
            core: self.core,
            enabled: &ep.in_enabled,
            max_packet_size: &ep.in_max_packet_size,
        }
    }
}

impl<'d> IsoOutStream<'d> {
    /// A handle that watches this stream from elsewhere, see [`StreamMonitor`].
    pub fn monitor(&self) -> StreamMonitor<'d> {
        let ep: &'d EpState = self.ep;
        StreamMonitor {
            core: self.core,
            enabled: &ep.out_enabled,
            max_packet_size: &ep.out_max_packet_size,
        }
    }
}

/// Watches a stream without taking or giving packets: whether the host has enabled the endpoint,
/// its packet size, and the stream's counters. Its waits share the stream's waker: run them in the
/// task that uses the stream, or expect extra wakes.
#[derive(Clone, Copy)]
pub struct StreamMonitor<'d> {
    core: &'static StreamCore,
    enabled: &'d AtomicBool,
    max_packet_size: &'d AtomicU16,
}

impl StreamMonitor<'_> {
    /// Whether the host has enabled the endpoint (selected its alternate setting).
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    /// Waits until the host enables the endpoint.
    pub async fn wait_enabled(&self) {
        self.wait_for(true).await
    }

    /// Waits until the host disables the endpoint.
    pub async fn wait_disabled(&self) {
        self.wait_for(false).await
    }

    async fn wait_for(&self, enabled: bool) {
        poll_fn(|cx| {
            self.core.waker.register(cx.waker());
            if self.enabled.load(Ordering::Acquire) == enabled {
                Poll::Ready(())
            } else {
                Poll::Pending
            }
        })
        .await
    }

    /// The endpoint's max packet size at the speed of the last bus reset.
    pub fn max_packet_size(&self) -> u16 {
        self.max_packet_size.load(Ordering::Relaxed)
    }

    /// The counters since the host last enabled the endpoint.
    pub fn counters(&self) -> StreamCounters {
        self.core.counters()
    }
}

fn stream_ref(p: *mut StreamCore) -> Option<&'static StreamCore> {
    // SAFETY: only `into_iso_stream` stores a pointer here, to the core of a `'static` ring.
    unsafe { p.as_ref() }
}

// ---------------------------------------------------------------------------------------------
// State

struct ControlState {
    setup_data: [AtomicU32; 2],
    /// STUP came: `setup_data` holds the SETUP of a transfer that is now under way.
    setup_ready: AtomicBool,
    /// A SETUP arrived. It ends every stage of the transfer before it.
    setup_pending: AtomicBool,
    /// Bytes still to come in the OUT data stage of the present control transfer.
    out_remaining: AtomicU16,
}

struct BusState {
    waker: AtomicWaker,
    /// Woken by each step of an endpoint stop, and by each bus event.
    seq_waker: AtomicWaker,
    /// The OUT endpoint being stopped through the global OUT NAK, or [`NO_EP`].
    gonak_ep: AtomicU8,
    gonak_state: AtomicU8,
}

/// The state of one endpoint number, both directions.
pub struct EpState {
    in_waker: AtomicWaker,
    out_waker: AtomicWaker,
    // Written during driver creation and endpoint allocation (before Driver::start), read-only afterward.
    in_alloc: UnsafeCell<Option<EndpointData>>,
    out_alloc: UnsafeCell<Option<EndpointData>>,
    /// RAM mirror of DIEPCTL/DOEPCTL.USBAEP, which on some chips (nRF54LM20A) can't be read without
    /// VBUS.
    in_enabled: AtomicBool,
    out_enabled: AtomicBool,
    /// The max packet size at the speed of the last bus reset.
    in_max_packet_size: AtomicU16,
    out_max_packet_size: AtomicU16,
    /// DMA buffers of one max-size packet, word aligned.
    in_buf: AtomicPtr<u32>,
    out_buf: AtomicPtr<u32>,
    /// OUT: XFRSIZ of the armed transfer.
    out_xfrsiz: AtomicU16,
    /// OUT: the length of the packet in `out_buf`, or [`NO_LEN`].
    out_len: AtomicU16,
    /// OUT: armed and waiting for a packet.
    out_armed: AtomicBool,
    /// OUT isochronous: the frame the endpoint is armed for.
    iso_out_frame: AtomicU16,
    /// IN: a packet is armed and not yet sent.
    in_busy: AtomicBool,
    /// IN: DMA address and length of the armed packet, to arm it again after a missed frame.
    in_addr: AtomicU32,
    in_len: AtomicU16,
    /// IN isochronous: the frame the packet is armed for, and the service interval.
    iso_in_frame: AtomicU16,
    iso_in_interval: AtomicU16,
    /// IN: the stop sequence in progress, `SEQ_*`.
    in_seq: AtomicU8,
    in_stream: AtomicPtr<StreamCore>,
    out_stream: AtomicPtr<StreamCore>,
}

// SAFETY: `in_alloc`/`out_alloc` are written only before the USB stack starts; everything else is
// atomic.
unsafe impl Send for EpState {}
unsafe impl Sync for EpState {}

impl EpState {
    const fn new() -> Self {
        Self {
            in_waker: AtomicWaker::new(),
            out_waker: AtomicWaker::new(),
            in_alloc: UnsafeCell::new(None),
            out_alloc: UnsafeCell::new(None),
            in_enabled: AtomicBool::new(false),
            out_enabled: AtomicBool::new(false),
            in_max_packet_size: AtomicU16::new(0),
            out_max_packet_size: AtomicU16::new(0),
            in_buf: AtomicPtr::new(core::ptr::null_mut()),
            out_buf: AtomicPtr::new(core::ptr::null_mut()),
            out_xfrsiz: AtomicU16::new(0),
            out_len: AtomicU16::new(NO_LEN),
            out_armed: AtomicBool::new(false),
            iso_out_frame: AtomicU16::new(0),
            in_busy: AtomicBool::new(false),
            in_addr: AtomicU32::new(0),
            in_len: AtomicU16::new(0),
            iso_in_frame: AtomicU16::new(0),
            iso_in_interval: AtomicU16::new(1),
            in_seq: AtomicU8::new(SEQ_IDLE),
            in_stream: AtomicPtr::new(core::ptr::null_mut()),
            out_stream: AtomicPtr::new(core::ptr::null_mut()),
        }
    }

    fn alloc(&self, dir: Direction) -> Option<&EndpointData> {
        // SAFETY: written only before the stack starts.
        unsafe {
            match dir {
                Direction::In => (*self.in_alloc.get()).as_ref(),
                Direction::Out => (*self.out_alloc.get()).as_ref(),
            }
        }
    }

    fn max_packet_size(&self, dir: Direction) -> u16 {
        match dir {
            Direction::In => self.in_max_packet_size.load(Ordering::Relaxed),
            Direction::Out => self.out_max_packet_size.load(Ordering::Relaxed),
        }
    }

    fn set_max_packet_size(&self, dir: Direction, max_packet_size: u16) {
        match dir {
            Direction::In => self.in_max_packet_size.store(max_packet_size, Ordering::Relaxed),
            Direction::Out => self.out_max_packet_size.store(max_packet_size, Ordering::Relaxed),
        }
    }

    fn is_iso(&self, dir: Direction) -> bool {
        self.alloc(dir)
            .is_some_and(|ep| ep.ep_type == EndpointType::Isochronous)
    }

    /// Whether OUT is armed, and the length of the packet that waits, or [`NO_LEN`].
    ///
    /// The flag is read first. The interrupt handler clears it and sets the length in one go, so
    /// "not armed" and then "no packet" means that nothing is under way, and the caller may arm.
    /// In the other order, a packet that comes between the two reads looks the same, and arming
    /// throws it away.
    fn out_state(&self) -> (bool, u16) {
        self.out_state_with(|| ())
    }

    /// [`Self::out_state`], with something that happens between the two reads.
    #[inline(always)]
    fn out_state_with(&self, between: impl FnOnce()) -> (bool, u16) {
        let armed = self.out_armed.load(Ordering::Acquire);
        between();
        (armed, self.out_len.load(Ordering::Acquire))
    }

    /// Forgets every transfer, for a bus reset or the loss of VBUS.
    fn forget(&self) {
        self.out_len.store(NO_LEN, Ordering::Release);
        self.out_armed.store(false, Ordering::Release);
        self.in_busy.store(false, Ordering::Release);
        self.in_seq.store(SEQ_IDLE, Ordering::Release);
        for s in [&self.in_stream, &self.out_stream] {
            if let Some(core) = stream_ref(s.load(Ordering::Acquire)) {
                core.active.store(false, Ordering::Release);
                core.waker.wake();
            }
        }
    }
}

/// Storage of the driver's state.
pub struct StateStorage<const EP_COUNT: usize, M = CriticalSectionRawMutex>
where
    M: SharedRawMutex,
{
    cp: ControlState,
    eps: [EpState; EP_COUNT],
    bus: BusState,
    mutex: M,
}

impl<const EP_COUNT: usize, M> StateStorage<EP_COUNT, M>
where
    M: SharedRawMutex,
{
    /// Creates a new `StateStorage`.
    pub const fn new(mutex: M) -> Self {
        Self {
            cp: ControlState {
                setup_data: [const { AtomicU32::new(0) }; 2],
                setup_ready: AtomicBool::new(false),
                setup_pending: AtomicBool::new(false),
                out_remaining: AtomicU16::new(0),
            },
            eps: [const { EpState::new() }; EP_COUNT],
            bus: BusState {
                waker: AtomicWaker::new(),
                seq_waker: AtomicWaker::new(),
                gonak_ep: AtomicU8::new(NO_EP),
                gonak_state: AtomicU8::new(GONAK_IDLE),
            },
            mutex,
        }
    }

    /// Borrows this storage as a [`State`] for [`OtgInstance`].
    pub fn as_state(&self) -> State<'_, M> {
        State {
            cp: &self.cp,
            eps: self.eps.as_slice(),
            bus: &self.bus,
            mutex: self.mutex.share(),
        }
    }
}

/// Borrow of [`StateStorage`], shared by the driver, the bus, the endpoints and [`on_interrupt`].
pub struct State<'d, M = CriticalSectionRawMutex>
where
    M: SharedRawMutex,
{
    cp: &'d ControlState,
    eps: &'d [EpState],
    bus: &'d BusState,
    mutex: M,
}

impl<'d, M> Clone for State<'d, M>
where
    M: SharedRawMutex,
{
    fn clone(&self) -> Self {
        Self {
            cp: self.cp,
            eps: self.eps,
            bus: self.bus,
            mutex: self.mutex.share(),
        }
    }
}

impl<'d, M> State<'d, M>
where
    M: SharedRawMutex,
{
    /// The number of endpoint numbers this state has room for.
    pub fn endpoint_count(&self) -> usize {
        self.eps.len()
    }

    fn alloc(&self, dir: Direction, index: usize) -> Option<&EndpointData> {
        self.eps[index].alloc(dir)
    }

    fn reset(&self) {
        for ep in self.eps {
            // SAFETY: no other driver uses this state.
            unsafe {
                *ep.in_alloc.get() = None;
                *ep.out_alloc.get() = None;
            }
            ep.in_enabled.store(false, Ordering::Release);
            ep.out_enabled.store(false, Ordering::Release);
            ep.in_stream.store(core::ptr::null_mut(), Ordering::Release);
            ep.out_stream.store(core::ptr::null_mut(), Ordering::Release);
            ep.forget();
        }
        self.cp.setup_ready.store(false, Ordering::Release);
        self.cp.setup_pending.store(false, Ordering::Release);
        self.bus.gonak_ep.store(NO_EP, Ordering::Release);
        self.bus.gonak_state.store(GONAK_IDLE, Ordering::Release);
    }

    fn tx_fifo_in_use(&self, fifo: u8) -> bool {
        (0..self.endpoint_count()).any(|i| self.alloc(Direction::In, i).is_some_and(|ep| ep.tx_fifo == fifo))
    }

    fn alloc_tx_fifo(&self, index: usize, tx_fifo_count: u8) -> Option<u8> {
        if tx_fifo_count == 0 {
            return None;
        }
        if index == 0 {
            (!self.tx_fifo_in_use(0)).then_some(0)
        } else {
            (1..tx_fifo_count).find(|&fifo| !self.tx_fifo_in_use(fifo))
        }
    }

    fn tx_fifo_words(&self) -> u16 {
        (0..self.endpoint_count())
            .filter_map(|i| self.alloc(Direction::In, i))
            .map(|ep| ep.fifo_size_words)
            .sum()
    }

    /// RX FIFO words for the OUT endpoints, with `new` (type, packet words) about to be allocated.
    /// The same rule as the slave-mode driver: the largest packet, two back-to-back packets, at
    /// high speed one packet of every periodic endpoint, each with a status word, and two words
    /// per OUT endpoint.
    fn rx_fifo_words(&self, high_speed: bool, new: Option<(EndpointType, u16)>) -> u16 {
        let mut count = 0;
        let mut largest = 0;
        let mut bulk = 0;
        let mut periodic = [0u16; 2];
        let mut periodic_sum = 0;
        let eps = (0..self.endpoint_count())
            .filter_map(|i| self.alloc(Direction::Out, i))
            .map(|ep| (ep.ep_type, ep.fifo_size_words))
            .chain(new);
        for (ep_type, words) in eps {
            count += 1;
            largest = largest.max(words);
            match ep_type {
                EndpointType::Bulk => bulk = bulk.max(words),
                EndpointType::Isochronous | EndpointType::Interrupt => {
                    periodic_sum += words + 1;
                    if words > periodic[0] {
                        periodic = [words, periodic[0]];
                    } else {
                        periodic[1] = periodic[1].max(words);
                    }
                }
                EndpointType::Control => {}
            }
        }
        let (p1, p2) = if periodic[0] > bulk {
            (periodic[0], bulk.max(periodic[1]))
        } else {
            (bulk, bulk)
        };
        let with_status = |words: u16| if words == 0 { 0 } else { words + 1 };
        let words = with_status(largest).max(with_status(p1) + with_status(p2));
        let words = if high_speed { words.max(periodic_sum) } else { words };
        words + 2 * count
    }

    fn irq_mask(&self, dir: Direction) -> u16 {
        (0..self.endpoint_count()).fold(0, |mask, i| {
            if self.alloc(dir, i).is_some() {
                mask | (1 << i)
            } else {
                mask
            }
        })
    }
}

/// Hardware-dependent configuration of the core, for [`Driver::new`].
pub struct OtgInstance<'d, M = CriticalSectionRawMutex>
where
    M: SharedRawMutex,
{
    /// The USB peripheral.
    pub regs: Otg,
    /// Shared driver/interrupt state from [`StateStorage::as_state`].
    pub state: State<'d, M>,
    /// FIFO depth in words.
    pub fifo_depth_words: u16,
    /// The PHY type.
    pub phy_type: PhyType,
    /// Extra RX FIFO words needed by some implementations.
    pub extra_rx_fifo_words: u16,
    /// Number of TX FIFOs.
    pub tx_fifo_count: u8,
    /// Gate HCLK while the bus is suspended.
    pub hclk_gating: bool,
    /// Function to calculate TRDT value based on some internal clock speed.
    pub calculate_trdt_fn: fn(speed: vals::Dspd) -> u8,
}

// ---------------------------------------------------------------------------------------------
// Interrupt handler

/// Handles the USB interrupt.
///
/// # Safety
///
/// Call it only from the interrupt of the core that `r` points to, with the state of its driver.
pub unsafe fn on_interrupt<M>(r: Otg, state: &State<'_, M>)
where
    M: SharedRawMutex,
{
    let st = state;
    let ints = r.gintsts().read();

    if ints.wkupint() || ints.usbsusp() || ints.usbrst() || ints.enumdne() || ints.otgint() || ints.srqint() {
        // Mask the bus events until Bus::poll has handled them.
        st.mutex.lock(|| {
            r.gintmsk().write(|w| {
                w.set_iepint(true);
                w.set_oepint(true);
            })
        });
        st.bus.waker.wake();
        st.bus.seq_waker.wake();
        // A control stage waits on EP0 OUT. Wake it to check for a reset.
        st.eps[0].out_waker.wake();
    }

    if ints.goutnakeff() && r.gintmsk().read().gonakeffm() {
        global_out_nak_effective(r, st);
    }

    if ints.oepint() {
        let mut mask = r.daint().read().oepint();
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let epint = r.doepint(i).read();
            r.doepint(i).write_value(epint);
            if i == 0 {
                ep0_out_interrupt(r, st, epint);
            } else {
                out_interrupt(r, st, i, epint);
            }
        }
    }

    if ints.iepint() {
        let mut mask = r.daint().read().iepint();
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let epint = r.diepint(i).read();
            r.diepint(i).write_value(epint);
            in_interrupt(r, st, i, epint);
        }
    }

    if ints.iisoixfr() {
        r.gintsts().write(|w| w.set_iisoixfr(true));
        incomplete_iso_in(r, st);
    }

    if ints.ipxfr_incompisoout() {
        r.gintsts().write(|w| w.set_ipxfr_incompisoout(true));
        incomplete_iso_out(r, st);
    }
}

fn ep0_out_interrupt<M: SharedRawMutex>(r: Otg, st: &State<'_, M>, epint: regs::Doepint) {
    let ep = &st.eps[0];
    if epint.stpktrx() || epint.stup() {
        // The core stores each SETUP 8 bytes after the last one and leaves the DMA address after it.
        let base = ep.out_buf.load(Ordering::Relaxed) as u32;
        let addr = r.doepdma(0).read();
        if addr >= base + 8 && addr <= base + 8 * u32::from(SETUP_COUNT) {
            let p = (addr - 8) as *const u32;
            // SAFETY: the address lies in EP0's DMA buffer, which the core has finished writing.
            let (a, b) = unsafe { (p.read_volatile(), p.add(1).read_volatile()) };
            st.cp.setup_data[0].store(a, Ordering::Relaxed);
            st.cp.setup_data[1].store(b, Ordering::Relaxed);
        }
        ep.out_armed.store(false, Ordering::Release);
        st.cp.setup_pending.store(true, Ordering::Release);
        if epint.stup() {
            st.cp.setup_ready.store(true, Ordering::Release);
        }
        ep.out_waker.wake();
    } else if epint.xfrc() {
        let len = ep
            .out_xfrsiz
            .load(Ordering::Relaxed)
            .saturating_sub(r.doeptsiz(0).read().xfrsiz() as u16);
        ep.out_armed.store(false, Ordering::Release);
        ep.out_len.store(len, Ordering::Release);
        ep.out_waker.wake();
    }

    if epint.stsphsrx() {
        // The host asks for the status stage of a control write. In buffer DMA mode EP0 IN must
        // get its NAK cleared here, or SETUP interrupts stop after the next control read.
        st.mutex.lock(|| {
            if r.diepctl(0).read().naksts() {
                r.diepctl(0).modify(|w| {
                    w.set_epena(false);
                    w.set_cnak(true);
                });
            }
        });
    }
}

fn out_interrupt<M: SharedRawMutex>(r: Otg, st: &State<'_, M>, i: usize, epint: regs::Doepint) {
    let ep = &st.eps[i];
    if epint.xfrc() {
        if let Some(core) = stream_ref(ep.out_stream.load(Ordering::Acquire)) {
            stream_out_done(r, st, i, core);
        } else {
            let len = ep
                .out_xfrsiz
                .load(Ordering::Relaxed)
                .saturating_sub(r.doeptsiz(i).read().xfrsiz() as u16);
            ep.out_armed.store(false, Ordering::Release);
            ep.out_len.store(len, Ordering::Release);
            ep.out_waker.wake();
        }
    }

    if epint.epdisd()
        && st.bus.gonak_ep.load(Ordering::Acquire) == i as u8
        && st.bus.gonak_state.load(Ordering::Acquire) == GONAK_EPDIS
    {
        st.mutex.lock(|| r.dctl().modify(|w| w.set_cgonak(true)));
        st.bus.gonak_state.store(GONAK_DONE, Ordering::Release);
        st.bus.seq_waker.wake();
        ep.out_waker.wake();
    }
}

fn global_out_nak_effective<M: SharedRawMutex>(r: Otg, st: &State<'_, M>) {
    st.mutex.lock(|| {
        r.gintmsk().modify(|w| w.set_gonakeffm(false));
        let i = st.bus.gonak_ep.load(Ordering::Acquire);
        if i == NO_EP || st.bus.gonak_state.load(Ordering::Acquire) != GONAK_WAIT {
            return;
        }
        let i = usize::from(i);
        if r.doepctl(i).read().epena() {
            st.bus.gonak_state.store(GONAK_EPDIS, Ordering::Release);
            r.doepctl(i).modify(|w| {
                w.set_snak(true);
                w.set_epdis(true);
            });
        } else {
            r.dctl().modify(|w| w.set_cgonak(true));
            st.bus.gonak_state.store(GONAK_DONE, Ordering::Release);
        }
    });
    st.bus.seq_waker.wake();
}

fn in_interrupt<M: SharedRawMutex>(r: Otg, st: &State<'_, M>, i: usize, epint: regs::Diepint) {
    let ep = &st.eps[i];

    if epint.xfrc() {
        // Collected while a requeue started: the requeue is moot.
        if ep.in_seq.load(Ordering::Acquire) == SEQ_REQUEUE {
            ep.in_seq.store(SEQ_IDLE, Ordering::Release);
        }
        match stream_ref(ep.in_stream.load(Ordering::Acquire)) {
            Some(core) if i != 0 => stream_in_done(r, st, i, core),
            _ => {
                ep.in_busy.store(false, Ordering::Release);
                ep.in_waker.wake();
            }
        }
    }

    if epint.inepne() {
        st.mutex.lock(|| match ep.in_seq.load(Ordering::Acquire) {
            SEQ_REQUEUE | SEQ_DISABLE if r.diepctl(i).read().epena() => {
                r.diepctl(i).modify(|w| {
                    w.set_snak(true);
                    w.set_epdis(true);
                });
            }
            // Collected after all; the transfer complete interrupt reports it.
            SEQ_REQUEUE => ep.in_seq.store(SEQ_IDLE, Ordering::Release),
            SEQ_DISABLE => in_stopped(r, st, i),
            _ => {}
        });
    }

    if epint.epdisd() {
        st.mutex.lock(|| match ep.in_seq.load(Ordering::Acquire) {
            SEQ_REQUEUE => {
                // The host did not poll in the packet's frame. Arm the same packet for the next one.
                if let Some(fifo) = ep.alloc(Direction::In).map(|a| a.tx_fifo) {
                    flush_tx_fifo(r, fifo);
                }
                let mask = frame_mask(high_speed(r));
                let next = r.dsts().read().fnsof().wrapping_add(1) & mask;
                arm_in_packet(
                    r,
                    ep,
                    i,
                    ep.in_addr.load(Ordering::Relaxed),
                    ep.in_len.load(Ordering::Relaxed),
                    Some(next),
                );
                ep.in_seq.store(SEQ_IDLE, Ordering::Release);
                if let Some(core) = stream_ref(ep.in_stream.load(Ordering::Acquire)) {
                    bump(&core.missed, 1);
                }
            }
            SEQ_DISABLE => in_stopped(r, st, i),
            _ => {}
        });
    }
}

/// The last step of an IN stop: flush, report.
fn in_stopped<M: SharedRawMutex>(r: Otg, st: &State<'_, M>, i: usize) {
    let ep = &st.eps[i];
    if let Some(fifo) = ep.alloc(Direction::In).map(|a| a.tx_fifo) {
        flush_tx_fifo(r, fifo);
    }
    ep.in_busy.store(false, Ordering::Release);
    ep.in_seq.store(SEQ_DONE, Ordering::Release);
    st.bus.seq_waker.wake();
    ep.in_waker.wake();
}

/// At the periodic frame interval an isochronous IN endpoint is still armed. Start the requeue of a
/// packet whose frame has passed.
///
/// The interrupt also comes while the packet is armed for the next frame, as it normally is by then.
/// If the handler runs only after that frame has begun, the packet is due but not yet polled: it must
/// stay. A packet that the host did not collect therefore waits one frame more for its requeue.
fn incomplete_iso_in<M: SharedRawMutex>(r: Otg, st: &State<'_, M>) {
    let dsts = r.dsts().read();
    let now = dsts.fnsof();
    let mask = frame_mask(dsts.enumspd() == vals::Dspd::HIGH_SPEED);
    for i in 1..st.endpoint_count() {
        let ep = &st.eps[i];
        if !ep.is_iso(Direction::In) {
            continue;
        }
        st.mutex.lock(|| {
            if !r.diepctl(i).read().epena()
                || ep.in_seq.load(Ordering::Acquire) != SEQ_IDLE
                || !frame_passed(
                    ep.iso_in_frame.load(Ordering::Relaxed),
                    now,
                    ep.iso_in_interval.load(Ordering::Relaxed),
                    mask,
                )
            {
                return;
            }
            ep.in_seq.store(SEQ_REQUEUE, Ordering::Release);
            r.diepctl(i).modify(|w| w.set_snak(true));
        });
    }
}

/// At the periodic frame interval: an isochronous OUT endpoint was armed for the frame that ends
/// now and got no packet. Keep it armed for the next frame.
fn incomplete_iso_out<M: SharedRawMutex>(r: Otg, st: &State<'_, M>) {
    let dsts = r.dsts().read();
    let now = dsts.fnsof();
    let mask = frame_mask(dsts.enumspd() == vals::Dspd::HIGH_SPEED);
    let odd = now & 1 == 1;
    let next = now.wrapping_add(1) & mask;
    for i in 1..st.endpoint_count() {
        let ep = &st.eps[i];
        if !ep.is_iso(Direction::Out) || st.bus.gonak_ep.load(Ordering::Acquire) == i as u8 {
            continue;
        }
        st.mutex.lock(|| {
            let ctl = r.doepctl(i).read();
            if ctl.epena() && ctl.eonum_dpid() == odd {
                r.doepctl(i).modify(|w| set_out_parity(w, next));
                ep.iso_out_frame.store(next, Ordering::Relaxed);
                if let Some(core) = stream_ref(ep.out_stream.load(Ordering::Acquire))
                    && core.last_frame.load(Ordering::Relaxed) != NO_FRAME
                {
                    bump(&core.missed, 1);
                }
            }
        });
    }
}

/// Arms an IN packet at `addr`. With `frame`, an isochronous packet for that frame.
///
/// Call with the mutex held, or from the interrupt handler.
fn arm_in_packet(r: Otg, ep: &EpState, i: usize, addr: u32, len: u16, frame: Option<u16>) {
    r.dieptsiz(i).write(|w| {
        w.set_mcnt(1);
        w.set_pktcnt(1);
        w.set_xfrsiz(u32::from(len));
    });
    r.diepdma(i).write_value(addr);
    ep.in_addr.store(addr, Ordering::Relaxed);
    ep.in_len.store(len, Ordering::Relaxed);
    if let Some(frame) = frame {
        ep.iso_in_frame.store(frame, Ordering::Relaxed);
    }
    ep.in_busy.store(true, Ordering::Release);
    r.diepctl(i).modify(|w| {
        if let Some(frame) = frame {
            set_in_parity(w, frame);
        }
        w.set_cnak(true);
        w.set_epena(true);
    });
}

/// Arms an OUT transfer of one packet into `addr`. With `frame`, an isochronous one for that frame.
///
/// Call with the mutex held, or from the interrupt handler.
fn arm_out_packet(r: Otg, ep: &EpState, i: usize, addr: u32, xfrsiz: u16, frame: Option<u16>) {
    r.doeptsiz(i).write(|w| {
        w.set_pktcnt(1);
        w.set_xfrsiz(u32::from(xfrsiz));
    });
    r.doepdma(i).write_value(addr);
    ep.out_xfrsiz.store(xfrsiz, Ordering::Relaxed);
    if let Some(frame) = frame {
        ep.iso_out_frame.store(frame, Ordering::Relaxed);
    }
    ep.out_armed.store(true, Ordering::Release);
    r.doepctl(i).modify(|w| {
        if let Some(frame) = frame {
            set_out_parity(w, frame);
        }
        w.set_cnak(true);
        w.set_epena(true);
    });
}

/// Arms the next slot of an OUT stream, or the spare buffer if the ring is full.
fn arm_out_stream(r: Otg, ep: &EpState, i: usize, core: &StreamCore, frame: u16) {
    let head = core.head.load(Ordering::Relaxed);
    let tail = core.tail.load(Ordering::Acquire);
    let (slot, addr) = if head.wrapping_sub(tail) < core.slot_count() {
        let slot = head & core.mask.load(Ordering::Relaxed);
        (slot, core.slot_ptr(slot) as u32)
    } else {
        (NO_SLOT, core.spare.load(Ordering::Relaxed) as u32)
    };
    core.armed_slot.store(slot, Ordering::Relaxed);
    arm_out_packet(r, ep, i, addr, core.armed_xfrsiz.load(Ordering::Relaxed), Some(frame));
}

/// An OUT stream received the packet of its armed transfer. Store it and arm the next one.
fn stream_out_done<M: SharedRawMutex>(r: Otg, st: &State<'_, M>, i: usize, core: &StreamCore) {
    let ep = &st.eps[i];
    let len = core
        .armed_xfrsiz
        .load(Ordering::Relaxed)
        .saturating_sub(r.doeptsiz(i).read().xfrsiz() as u16);
    let dsts = r.dsts().read();
    let now = dsts.fnsof();
    let mask = frame_mask(dsts.enumspd() == vals::Dspd::HIGH_SPEED);
    let frame = event_frame(now, ep.iso_out_frame.load(Ordering::Relaxed) & 1 == 1, mask);
    let interval = core.interval.load(Ordering::Relaxed);

    let slot = core.armed_slot.load(Ordering::Relaxed);
    if slot == NO_SLOT {
        bump(&core.dropped, 1);
    } else {
        core.len_cell(slot).store(len, Ordering::Relaxed);
        core.frame_cell(slot).store(frame, Ordering::Relaxed);
        core.head
            .store(core.head.load(Ordering::Relaxed).wrapping_add(1), Ordering::Release);
        bump(&core.packets, 1);
    }

    let last = core.last_frame.load(Ordering::Relaxed);
    if last != NO_FRAME {
        let packets = (frame.wrapping_sub(last) & mask) / interval;
        if packets > 1 {
            bump(&core.gaps, u32::from(packets - 1));
        }
    }
    core.last_frame.store(frame, Ordering::Relaxed);

    let mut next = frame.wrapping_add(interval) & mask;
    let ahead = next.wrapping_sub(now) & mask;
    if ahead == 0 {
        // The next packet's frame has begun: its packet may have come already.
        bump(&core.late, 1);
    } else if ahead > interval {
        // The next packet's frame has passed.
        bump(&core.late, 1);
        next = now.wrapping_add(1) & mask;
    }
    st.mutex.lock(|| {
        if core.active.load(Ordering::Acquire) {
            arm_out_stream(r, ep, i, core, next);
        } else {
            ep.out_armed.store(false, Ordering::Release);
        }
    });

    if core.fill() >= core.threshold.load(Ordering::Relaxed) {
        core.waker.wake();
    }
}

/// Arms the next packet of an IN stream for `frame`: the oldest one in the ring, or what
/// [`Underrun`] says.
fn arm_in_stream(r: Otg, ep: &EpState, i: usize, core: &StreamCore, frame: u16) {
    let head = core.head.load(Ordering::Acquire);
    let tail = core.tail.load(Ordering::Relaxed);
    let (slot, addr, len) = if head != tail {
        let slot = tail & core.mask.load(Ordering::Relaxed);
        let len = core.len_cell(slot).load(Ordering::Relaxed);
        (slot, core.slot_ptr(slot) as u32, len)
    } else {
        bump(&core.underruns, 1);
        let len = match core.underrun() {
            Underrun::Silence(len) => len,
            Underrun::Repeat | Underrun::Zlp => 0,
        };
        (NO_SLOT, core.spare.load(Ordering::Relaxed) as u32, len)
    };
    core.armed_slot.store(slot, Ordering::Relaxed);
    ep.iso_in_interval
        .store(core.interval.load(Ordering::Relaxed), Ordering::Relaxed);
    arm_in_packet(r, ep, i, addr, len, Some(frame));
}

/// Whether an IN stream releases the slot of the packet it has just sent, with `queued` packets
/// in the ring counting that one. With [`Underrun::Repeat`] the last packet stays until a newer
/// one is queued, so that it can go out again.
fn release_sent(underrun: Underrun, queued: u32) -> bool {
    underrun != Underrun::Repeat || queued > 1
}

/// An IN stream's packet was collected. Release its slot and arm the next packet for the next poll.
fn stream_in_done<M: SharedRawMutex>(r: Otg, st: &State<'_, M>, i: usize, core: &StreamCore) {
    let ep = &st.eps[i];
    let dsts = r.dsts().read();
    let now = dsts.fnsof();
    let mask = frame_mask(dsts.enumspd() == vals::Dspd::HIGH_SPEED);
    let poll = event_frame(now, ep.iso_in_frame.load(Ordering::Relaxed) & 1 == 1, mask);
    let interval = core.interval.load(Ordering::Relaxed);

    if core.armed_slot.load(Ordering::Relaxed) != NO_SLOT {
        bump(&core.packets, 1);
        let head = core.head.load(Ordering::Acquire);
        let tail = core.tail.load(Ordering::Relaxed);
        if release_sent(core.underrun(), head.wrapping_sub(tail)) {
            core.tail.store(tail.wrapping_add(1), Ordering::Release);
        }
    }

    let mut next = poll.wrapping_add(interval) & mask;
    let ahead = next.wrapping_sub(now) & mask;
    if ahead == 0 {
        // Armed in its own frame: the host may have polled already, then the requeue moves it on.
        bump(&core.late, 1);
    } else if ahead > interval {
        bump(&core.late, 1);
        next = now.wrapping_add(1) & mask;
    }
    st.mutex.lock(|| {
        if core.active.load(Ordering::Acquire) {
            arm_in_stream(r, ep, i, core, next);
        } else {
            ep.in_busy.store(false, Ordering::Release);
        }
    });

    if core.slot_count() - core.fill() >= core.threshold.load(Ordering::Relaxed) {
        core.waker.wake();
    }
}

// ---------------------------------------------------------------------------------------------
// Driver

/// USB driver on buffer DMA.
pub struct Driver<'d, M = CriticalSectionRawMutex>
where
    M: SharedRawMutex,
{
    config: Config,
    /// Word-aligned start and size in words of the buffer for the endpoints' DMA buffers.
    ep_buffer: *mut u32,
    ep_buffer_words: usize,
    ep_buffer_used: usize,
    instance: OtgInstance<'d, M>,
    _buffer: PhantomData<&'d mut [u8]>,
}

impl<'d, M> Driver<'d, M>
where
    M: SharedRawMutex,
{
    /// Creates the driver.
    ///
    /// `ep_buffer` holds the DMA buffers: one max-size packet for each endpoint and direction,
    /// word aligned, and at least 24 bytes for EP0 OUT (three SETUP packets). Endpoint allocation
    /// fails if it is too small. `instance.state` must not be in use by another driver.
    pub fn new(ep_buffer: &'d mut [u8], instance: OtgInstance<'d, M>, config: Config) -> Self {
        instance.state.reset();
        let skip = ep_buffer.as_ptr().align_offset(4).min(ep_buffer.len());
        let words = (ep_buffer.len() - skip) / 4;
        // SAFETY: `skip` is within the buffer.
        let start = unsafe { ep_buffer.as_mut_ptr().add(skip) } as *mut u32;
        Self {
            config,
            ep_buffer: start,
            ep_buffer_words: words,
            ep_buffer_used: 0,
            instance,
            _buffer: PhantomData,
        }
    }

    fn take_buffer(&mut self, bytes: usize) -> Option<*mut u32> {
        let words = bytes.div_ceil(4);
        if self.ep_buffer_used + words > self.ep_buffer_words {
            return None;
        }
        // SAFETY: within the buffer, see the check above.
        let p = unsafe { self.ep_buffer.add(self.ep_buffer_used) };
        self.ep_buffer_used += words;
        Some(p)
    }

    fn needed_fifo_words(&self, new: Option<(Direction, EndpointType, u16)>) -> u16 {
        let st = &self.instance.state;
        let new_out = new.and_then(|(dir, ep_type, words)| (dir == Direction::Out).then_some((ep_type, words)));
        let new_in = new.map_or(0, |(dir, _, words)| if dir == Direction::In { words } else { 0 });
        self.instance.extra_rx_fifo_words
            + st.rx_fifo_words(self.instance.phy_type.high_speed(), new_out)
            + st.tx_fifo_words()
            + new_in
    }

    fn alloc_endpoint<D: Dir>(
        &mut self,
        ep_type: EndpointType,
        ep_addr: Option<EndpointAddress>,
        max_packet_size: u16,
        full_speed_max_packet_size: u16,
        interval: EndpointInterval,
    ) -> Result<Endpoint<'d, D, M>, EndpointAllocError> {
        let dir = D::dir();
        let buffer_size = max_packet_size.max(full_speed_max_packet_size);
        let fifo_size_words = match dir {
            Direction::Out => buffer_size.div_ceil(4),
            // INEPTXFD requires a minimum of 16 words.
            Direction::In => buffer_size.div_ceil(4).max(16),
        };
        if self.needed_fifo_words(Some((dir, ep_type, fifo_size_words))) > self.instance.fifo_depth_words {
            error!("Not enough FIFO capacity");
            return Err(EndpointAllocError);
        }

        let st = &self.instance.state;
        let count = st.endpoint_count();
        let index = match ep_addr {
            Some(addr) => {
                let i = addr.index();
                if i >= count || (i == 0 && ep_type != EndpointType::Control) || st.alloc(dir, i).is_some() {
                    return Err(EndpointAllocError);
                }
                i
            }
            None => (0..count)
                .find(|&i| (i != 0 || ep_type == EndpointType::Control) && st.alloc(dir, i).is_none())
                .ok_or_else(|| {
                    error!("No free endpoints available");
                    EndpointAllocError
                })?,
        };

        let tx_fifo = if dir == Direction::In {
            st.alloc_tx_fifo(index, self.instance.tx_fifo_count).ok_or_else(|| {
                error!("No free TX FIFO");
                EndpointAllocError
            })?
        } else {
            0
        };

        // EP0 OUT also takes up to three SETUP packets back to back.
        let dma_bytes = if index == 0 && dir == Direction::Out {
            usize::from(buffer_size).max(8 * usize::from(SETUP_COUNT))
        } else {
            usize::from(buffer_size)
        };
        let buf = self.take_buffer(dma_bytes).ok_or_else(|| {
            error!("Not enough endpoint DMA buffer capacity");
            EndpointAllocError
        })?;

        let st = &self.instance.state;
        let ep_state = &st.eps[index];
        let data = EndpointData {
            ep_type,
            max_packet_size,
            full_speed_max_packet_size,
            fifo_size_words,
            tx_fifo,
        };
        // SAFETY: before Driver::start, nothing else accesses the allocation.
        unsafe {
            match dir {
                Direction::In => *ep_state.in_alloc.get() = Some(data),
                Direction::Out => *ep_state.out_alloc.get() = Some(data),
            }
        }
        ep_state.set_max_packet_size(dir, max_packet_size);
        match dir {
            Direction::In => ep_state.in_buf.store(buf, Ordering::Relaxed),
            Direction::Out => ep_state.out_buf.store(buf, Ordering::Relaxed),
        }

        let mut info = EndpointInfo::new(
            EndpointAddress::from_parts(index, dir),
            ep_type,
            max_packet_size,
            interval,
        );
        info.full_speed_max_packet_size = full_speed_max_packet_size;

        Ok(Endpoint {
            _phantom: PhantomData,
            regs: self.instance.regs,
            info,
            state: ep_state,
            mutex: st.mutex.share(),
        })
    }
}

impl<'d, M> embassy_usb_driver::Driver<'d> for Driver<'d, M>
where
    M: SharedRawMutex + 'd,
{
    type EndpointOut = Endpoint<'d, Out, M>;
    type EndpointIn = Endpoint<'d, In, M>;
    type Bus = Bus<'d, M>;

    fn max_speed(&self) -> Speed {
        if self.instance.phy_type.high_speed() {
            Speed::High
        } else {
            Speed::Full
        }
    }

    fn alloc_endpoint_in(
        &mut self,
        config: &embassy_usb_driver::EndpointConfig,
    ) -> Result<Self::EndpointIn, EndpointAllocError> {
        self.alloc_endpoint(
            config.ep_type,
            config.addr,
            config.max_packet_size,
            config.full_speed_max_packet_size,
            config.interval,
        )
    }

    fn alloc_endpoint_out(
        &mut self,
        config: &embassy_usb_driver::EndpointConfig,
    ) -> Result<Self::EndpointOut, EndpointAllocError> {
        self.alloc_endpoint(
            config.ep_type,
            config.addr,
            config.max_packet_size,
            config.full_speed_max_packet_size,
            config.interval,
        )
    }

    fn start(mut self, control_max_packet_size: u16) -> Self::Bus {
        let ep_out = self
            .alloc_endpoint(
                EndpointType::Control,
                None,
                control_max_packet_size,
                control_max_packet_size,
                EndpointInterval::NONE,
            )
            .unwrap();
        let ep_in = self
            .alloc_endpoint(
                EndpointType::Control,
                None,
                control_max_packet_size,
                control_max_packet_size,
                EndpointInterval::NONE,
            )
            .unwrap();
        assert_eq!(ep_out.info.addr.index(), 0);
        assert_eq!(ep_in.info.addr.index(), 0);

        let control = ControlPipe {
            max_packet_size: control_max_packet_size,
            regs: self.instance.regs,
            cp: self.instance.state.cp,
            ep_out,
            ep_in,
            mutex: self.instance.state.mutex.share(),
            power_events: self.config.vbus_detection || self.config.vbus_valid_override,
        };
        Bus {
            config: self.config,
            inited: false,
            instance: self.instance,
            control,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Bus

/// USB bus on buffer DMA.
pub struct Bus<'d, M = CriticalSectionRawMutex>
where
    M: SharedRawMutex,
{
    config: Config,
    instance: OtgInstance<'d, M>,
    inited: bool,
    control: ControlPipe<'d, M>,
}

impl<'d, M> Bus<'d, M>
where
    M: SharedRawMutex,
{
    /// Applies a DWC2 core soft reset.
    pub fn core_soft_reset(&mut self) {
        let r = self.instance.regs;
        if !spin_until(|| r.grstctl().read().ahbidl()) {
            warn!("AHB did not get idle before the core reset");
        }
        r.grstctl().write(|w| w.set_csrst(true));
        if !spin_until(|| {
            let g = r.grstctl().read();
            !g.csrst() || g.csrstdone()
        }) {
            warn!("core reset timed out");
        }
        // On synchronous-reset cores, CSRSTDONE is W1C. Preserve it in the writeback so it gets cleared.
        r.grstctl().modify(|w| w.set_csrst(false));
    }

    /// Configures the core as a device with its internal high-speed PHY or its full-speed PHY.
    pub fn configure_as_device(&mut self) {
        let r = self.instance.regs;
        let phy_type = self.instance.phy_type;
        let hw_width = r.hwcfg4().read().utmi_phy_data_width();
        r.gusbcfg().write(|w| {
            w.set_fdmod(true);
            match phy_type {
                PhyType::InternalFullSpeed => {
                    w.set_physel(true);
                    w.set_ulpi_utmi_sel(false);
                    w.set_phyif(false);
                }
                PhyType::InternalHighSpeed => {
                    w.set_physel(false);
                    w.set_ulpi_utmi_sel(false);
                    w.set_phyif(hw_width == 1);
                    w.set_ulpievbusd(false);
                    w.set_ulpievbusi(false);
                    w.set_ulpifsls(false);
                    w.set_ulpicsm(false);
                }
                PhyType::ExternalFullSpeed | PhyType::ExternalHighSpeed => {
                    w.set_physel(false);
                    w.set_ulpi_utmi_sel(true);
                    w.set_phyif(false);
                    w.set_ddr_sel(false);
                    w.set_ulpievbusd(false);
                    w.set_ulpievbusi(false);
                    w.set_ulpifsls(false);
                    w.set_ulpicsm(false);
                }
            }
        });
        if !spin_until(|| !r.gintsts().read().cmod()) {
            warn!("the core did not enter device mode");
        }
    }

    fn set_clock_gating(&self, gated: bool) {
        self.instance.regs.pcgcctl().modify(|w| {
            w.set_stppclk(gated);
            if self.instance.phy_type.high_speed() && (self.instance.hclk_gating || !gated) {
                w.set_gatehclk(gated);
            }
        });
    }

    fn restore_irqs(&mut self) {
        let r = self.instance.regs;
        self.instance.state.mutex.lock(|| {
            r.gintmsk().modify(|w| {
                // The global OUT NAK interrupt stays as a stop sequence left it.
                w.set_usbrst(true);
                w.set_enumdnem(true);
                w.set_usbsuspm(true);
                w.set_wuim(true);
                w.set_iepint(true);
                w.set_oepint(true);
                w.set_srqim(true);
                w.set_otgint(true);
                w.set_iisoixfrm(true);
                w.set_ipxfrm_iisooxfrm(true);
                w.set_rxflvlm(false);
            })
        });
    }

    fn init(&mut self) {
        let r = self.instance.regs;
        self.set_clock_gating(false);
        r.dctl().write(|w| w.set_sdis(true));
        // The other fields keep their reset values. One of them is IPGISOCSUPT, which the core needs to
        // detect a token right after an isochronous OUT packet.
        r.dcfg().modify(|w| {
            // Still set if the device was addressed before `disable`.
            w.set_dad(0);
            w.set_pfivl(vals::Pfivl::FRAME_INTERVAL_80);
            w.set_dspd(self.instance.phy_type.to_dspd());
            if self.config.xcvrdly {
                w.set_xcvrdly(true);
            }
        });
        r.diepmsk().write(|w| {
            w.set_xfrcm(true);
            w.set_epdm(true);
            w.set_inepnem(true);
        });
        r.doepmsk().write(|w| {
            w.set_xfrcm(true);
            w.set_epdm(true);
            w.set_stupm(true);
            w.set_stsphsrxm(true);
        });
        r.gintmsk().write(|_| {});
        self.restore_irqs();
        r.gintsts().write_value(regs::Gintsts(0xFFFF_FFFF));
        // Keep the burst length of the reset value, as Zephyr does on this core.
        r.gahbcfg().modify(|w| {
            w.set_dmaen(true);
            w.set_gint(true);
        });
        r.dctl().write(|w| w.set_sdis(false));
    }

    fn init_fifo(&mut self) {
        let r = self.instance.regs;
        let st = &self.instance.state;
        st.mutex.lock(|| {
            let rx_words =
                self.instance.extra_rx_fifo_words + st.rx_fifo_words(self.instance.phy_type.high_speed(), None);
            r.grxfsiz().modify(|w| w.set_rxfd(rx_words));
            let mut top = rx_words;
            for i in 0..st.endpoint_count() {
                if let Some(ep) = st.alloc(Direction::In, i) {
                    let dieptxf = if ep.tx_fifo == 0 {
                        r.dieptxf0()
                    } else {
                        r.dieptxf(ep.tx_fifo as usize - 1)
                    };
                    dieptxf.write(|w| {
                        w.set_fd(ep.fifo_size_words);
                        w.set_sa(top);
                    });
                    top += ep.fifo_size_words;
                }
            }
            assert!(
                top <= self.instance.fifo_depth_words,
                "FIFO allocations exceeded maximum capacity"
            );
        });
        flush_tx_fifo(r, crate::TX_FIFO_ALL);
        flush_rx_fifo(r);
    }

    fn set_endpoint_speed(&mut self, full_speed: bool) {
        let r = self.instance.regs;
        let st = &self.instance.state;
        for i in 1..st.endpoint_count() {
            let ep = &st.eps[i];
            if let Some(a) = st.alloc(Direction::In, i) {
                let mps = a.max_packet_size_at(full_speed);
                ep.set_max_packet_size(Direction::In, mps);
                st.mutex.lock(|| r.diepctl(i).modify(|w| w.set_mpsiz(mps)));
            }
            if let Some(a) = st.alloc(Direction::Out, i) {
                let mps = a.max_packet_size_at(full_speed);
                ep.set_max_packet_size(Direction::Out, mps);
                st.mutex.lock(|| r.doepctl(i).modify(|w| w.set_mpsiz(mps)));
            }
        }
    }

    /// Stops a stale IN transfer at a bus reset, with short waits: the host does not poll then.
    fn stop_stale_in(r: Otg, i: usize) {
        r.diepctl(i).modify(|w| w.set_snak(true));
        if !spin_until(|| r.diepint(i).read().inepne()) {
            warn!("no NAK effective on in ep={} at reset", i);
        }
        r.diepctl(i).modify(|w| {
            w.set_snak(true);
            w.set_epdis(true);
        });
        if !spin_until(|| r.diepint(i).read().epdisd()) {
            warn!("no endpoint disabled on in ep={} at reset", i);
        }
        r.diepint(i).write(|w| {
            w.set_inepne(true);
            w.set_epdisd(true);
        });
    }

    fn configure_endpoints(&mut self) {
        let r = self.instance.regs;
        let st = &self.instance.state;

        st.cp.setup_ready.store(false, Ordering::Release);
        st.cp.setup_pending.store(false, Ordering::Release);
        for ep in st.eps {
            ep.forget();
        }
        if st.bus.gonak_ep.load(Ordering::Acquire) != NO_EP {
            st.mutex.lock(|| {
                r.dctl().modify(|w| w.set_cgonak(true));
                r.gintmsk().modify(|w| w.set_gonakeffm(false));
            });
            st.bus.gonak_ep.store(NO_EP, Ordering::Release);
            st.bus.gonak_state.store(GONAK_IDLE, Ordering::Release);
        }

        for i in 0..st.endpoint_count() {
            if let Some(ep) = st.alloc(Direction::In, i) {
                st.mutex.lock(|| {
                    // A transfer that the connection cut off leaves EPENA set through every reset.
                    if r.diepctl(i).read().epena() {
                        Self::stop_stale_in(r, i);
                        flush_tx_fifo(r, ep.tx_fifo);
                    }
                    r.diepctl(i).write(|w| {
                        if i == 0 {
                            w.set_mpsiz(ep0_mpsiz(ep.max_packet_size));
                        } else {
                            w.set_mpsiz(st.eps[i].max_packet_size(Direction::In));
                            w.set_eptyp(to_eptyp(ep.ep_type));
                            w.set_sd0pid_sevnfrm(true);
                            w.set_txfnum(ep.tx_fifo);
                            w.set_snak(true);
                        }
                    });
                });
                st.eps[i].in_enabled.store(i == 0, Ordering::Release);
            }
        }

        for i in 0..st.endpoint_count() {
            if let Some(ep) = st.alloc(Direction::Out, i) {
                st.mutex.lock(|| {
                    r.doepctl(i).write(|w| {
                        if i == 0 {
                            w.set_mpsiz(ep0_mpsiz(ep.max_packet_size));
                        } else {
                            w.set_mpsiz(st.eps[i].max_packet_size(Direction::Out));
                            w.set_eptyp(to_eptyp(ep.ep_type));
                            w.set_sd0pid_sevnfrm(true);
                            w.set_snak(true);
                        }
                    });
                });
                st.eps[i].out_enabled.store(i == 0, Ordering::Release);
            }
        }
        // In buffer DMA mode the core stores a SETUP only in an armed EP0 OUT.
        self.control.program_ep0_out(false, true);

        st.mutex.lock(|| {
            r.daintmsk().write(|w| {
                w.set_iepm(st.irq_mask(Direction::In));
                w.set_oepm(st.irq_mask(Direction::Out));
            })
        });

        for ep in st.eps {
            ep.in_waker.wake();
            ep.out_waker.wake();
        }
    }

    fn disable_all_endpoints(&mut self) {
        let r = self.instance.regs;
        let st = &self.instance.state;
        // VBUS is gone: the core can't complete a handshake. Forget the transfers; the next reset
        // configures the endpoints again.
        for i in 0..st.endpoint_count() {
            st.mutex.lock(|| {
                r.diepctl(i).modify(|w| w.set_usbaep(false));
                r.doepctl(i).modify(|w| w.set_usbaep(false));
            });
            let ep = &st.eps[i];
            ep.forget();
            ep.in_enabled.store(false, Ordering::Release);
            ep.out_enabled.store(false, Ordering::Release);
            ep.in_waker.wake();
            ep.out_waker.wake();
        }
    }

    /// Initializes the device core once, before polling for events.
    pub fn init_device(&mut self) {
        if !self.inited {
            self.init();
            self.inited = true;
        }
    }

    /// Deinitializes the device.
    pub fn deinit_device(&mut self) {
        if self.inited {
            self.inited = false;
            self.set_clock_gating(false);
            self.instance.regs.dctl().modify(|w| w.set_sdis(true));
            for ep in self.instance.state.eps {
                ep.forget();
                ep.in_enabled.store(false, Ordering::Release);
                ep.out_enabled.store(false, Ordering::Release);
                ep.in_waker.wake();
                ep.out_waker.wake();
            }
        }
    }

    /// Checks for bus events.
    fn poll_bus(&mut self, cx: &mut Context<'_>) -> Poll<Event> {
        if !self.inited {
            self.init_device();
            if !self.config.vbus_detection && !self.config.vbus_valid_override {
                return Poll::Ready(Event::PowerDetected);
            }
        }

        let r = self.instance.regs;
        let st = self.instance.state.clone();
        st.bus.waker.register(cx.waker());
        let mut ints = r.gintsts().read();

        if ints.srqint() {
            r.gintsts().write(|w| w.set_srqint(true));
            self.restore_irqs();
            if self.config.vbus_detection || self.config.vbus_valid_override {
                return Poll::Ready(Event::PowerDetected);
            }
        }

        if ints.otgint() {
            let otgints = r.gotgint().read();
            r.gotgint().write_value(otgints);
            self.restore_irqs();
            if otgints.sedet() && (self.config.vbus_detection || self.config.vbus_valid_override) {
                self.disable_all_endpoints();
                return Poll::Ready(Event::PowerRemoved);
            }
        }

        if ints.usbrst() {
            trace!("reset");
            self.set_clock_gating(false);
            self.init_fifo();
            self.configure_endpoints();
            st.mutex.lock(|| r.dcfg().modify(|w| w.set_dad(0)));
            // A suspend from before the reset no longer applies: the reset ends it.
            r.gintsts().write(|w| {
                w.set_usbrst(true);
                w.set_usbsusp(true);
            });
            ints.set_usbsusp(false);
            self.restore_irqs();
        }

        if ints.enumdne() {
            let speed = r.dsts().read().enumspd();
            let trdt = (self.instance.calculate_trdt_fn)(speed);
            r.gusbcfg().modify(|w| w.set_trdt(trdt));
            let usb_speed = match speed {
                vals::Dspd::HIGH_SPEED => Speed::High,
                vals::Dspd::FULL_SPEED_EXTERNAL | vals::Dspd::FULL_SPEED_INTERNAL => Speed::Full,
                vals::Dspd::LOW_SPEED => Speed::Low,
            };
            self.set_endpoint_speed(usb_speed != Speed::High);
            r.gintsts().write(|w| {
                w.set_usbsusp(true);
                w.set_enumdne(true);
            });
            self.restore_irqs();
            return Poll::Ready(Event::Reset(usb_speed));
        }

        if ints.usbsusp() {
            r.gintsts().write(|w| w.set_usbsusp(true));
            self.restore_irqs();
            self.set_clock_gating(true);
            return Poll::Ready(Event::Suspend);
        }

        if ints.wkupint() {
            self.set_clock_gating(false);
            r.gintsts().write(|w| w.set_wkupint(true));
            self.restore_irqs();
            return Poll::Ready(Event::Resume);
        }

        Poll::Pending
    }

    /// Stops a transfer on IN endpoint `i` through the interrupts: NAK, then disable, then flush.
    async fn disable_in(&self, i: usize) {
        let r = self.instance.regs;
        let st = &self.instance.state;
        stop_in(r, st, i, &st.bus.seq_waker).await;
    }

    /// Stops OUT endpoint `i` through the global OUT NAK and the interrupts.
    async fn disable_out(&self, i: usize) {
        let r = self.instance.regs;
        let st = &self.instance.state;
        let started = st.mutex.lock(|| {
            if !r.doepctl(i).read().epena() {
                return false;
            }
            st.bus.gonak_ep.store(i as u8, Ordering::Release);
            st.bus.gonak_state.store(GONAK_WAIT, Ordering::Release);
            r.dctl().modify(|w| w.set_sgonak(true));
            r.gintmsk().modify(|w| w.set_gonakeffm(true));
            true
        });
        if !started {
            return;
        }
        // The core makes the global OUT NAK effective at a frame boundary, about 1 ms on.
        poll_fn(|cx| {
            st.bus.seq_waker.register(cx.waker());
            if st.bus.gonak_state.load(Ordering::Acquire) == GONAK_DONE || bus_event_pending(r) {
                Poll::Ready(())
            } else {
                Poll::Pending
            }
        })
        .await;
        st.mutex.lock(|| {
            if st.bus.gonak_state.load(Ordering::Acquire) != GONAK_DONE {
                r.gintmsk().modify(|w| w.set_gonakeffm(false));
                r.dctl().modify(|w| w.set_cgonak(true));
            }
            st.bus.gonak_ep.store(NO_EP, Ordering::Release);
            st.bus.gonak_state.store(GONAK_IDLE, Ordering::Release);
        });
    }

    /// Starts an OUT stream: arms its first slot for the next frame.
    fn start_out_stream(&self, i: usize, core: &StreamCore) {
        let r = self.instance.regs;
        let st = &self.instance.state;
        let ep = &st.eps[i];
        let hs = high_speed(r);
        let mask = frame_mask(hs);
        let mps = ep.max_packet_size(Direction::Out);
        if usize::from(mps) > core.slot_bytes() {
            error!(
                "out ep={}: packets of {} bytes don't fit the IsoRing slots; the stream stays off",
                i, mps
            );
            return;
        }
        core.start(hs, mask);
        core.armed_xfrsiz.store(mps, Ordering::Relaxed);
        st.mutex.lock(|| {
            core.active.store(true, Ordering::Release);
            let next = r.dsts().read().fnsof().wrapping_add(1) & mask;
            arm_out_stream(r, ep, i, core, next);
        });
    }

    /// Starts an IN stream: arms its first packet for the next frame. Until the host polls, the
    /// requeue moves it on.
    fn start_in_stream(&self, i: usize, core: &StreamCore) {
        let r = self.instance.regs;
        let st = &self.instance.state;
        let ep = &st.eps[i];
        let hs = high_speed(r);
        let mask = frame_mask(hs);
        let mps = ep.max_packet_size(Direction::In);
        if usize::from(mps) > core.slot_bytes() {
            error!(
                "in ep={}: packets of {} bytes don't fit the IsoRing slots; the stream stays off",
                i, mps
            );
            return;
        }
        core.start(hs, mask);
        st.mutex.lock(|| {
            core.drop_stale();
            core.active.store(true, Ordering::Release);
            let next = r.dsts().read().fnsof().wrapping_add(1) & mask;
            arm_in_stream(r, ep, i, core, next);
        });
    }
}

/// Stops a transfer on IN endpoint `i`: NAK, then disable, then flush, each step on its interrupt.
/// Gives up at a bus reset or suspend, which reconfigures the endpoints.
async fn stop_in<M: SharedRawMutex>(r: Otg, st: &State<'_, M>, i: usize, waker: &AtomicWaker) {
    let ep = &st.eps[i];
    let started = st.mutex.lock(|| {
        if !r.diepctl(i).read().epena() {
            return false;
        }
        ep.in_seq.store(SEQ_DISABLE, Ordering::Release);
        r.diepctl(i).modify(|w| w.set_snak(true));
        true
    });
    if !started {
        return;
    }
    poll_fn(|cx| {
        waker.register(cx.waker());
        if ep.in_seq.load(Ordering::Acquire) == SEQ_DONE || bus_event_pending(r) {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    })
    .await;
    ep.in_seq.store(SEQ_IDLE, Ordering::Release);
}

impl<'d, M> embassy_usb_driver::Bus for Bus<'d, M>
where
    M: SharedRawMutex,
{
    async fn poll(&mut self) -> Event {
        loop {
            let r = self.instance.regs;
            let event = poll_fn(|cx| match self.poll_bus(cx) {
                Poll::Ready(evt) => Poll::Ready(Some(evt)),
                // A bus event goes first: it makes a SETUP received before it stale.
                Poll::Pending => {
                    self.control.ep_out.state.out_waker.register(cx.waker());
                    if self.control.cp.setup_ready.load(Ordering::Acquire) {
                        Poll::Ready(None)
                    } else {
                        // Keep EP0 OUT armed for the next SETUP, also after an aborted stage. The
                        // RAM flag, not the register: some cores hang on a read of DOEPCTL without
                        // VBUS.
                        if !self.control.ep_out.state.out_armed.load(Ordering::Acquire) {
                            self.control.arm_ep0_out(false);
                        }
                        Poll::Pending
                    }
                }
            })
            .await;
            if let Some(event) = event {
                return event;
            }

            // An IN stage that the host abandoned leaves its packet armed on EP0 IN.
            if r.diepctl(0).read().epena() {
                self.disable_in(0).await;
            }
            if let Some(setup) = self.control.take_setup() {
                return Event::Setup(setup);
            }
        }
    }

    fn control_max_packet_size(&self) -> usize {
        usize::from(self.control.max_packet_size)
    }

    async fn control_data_out(&mut self, buf: &mut [u8]) -> Result<usize, EndpointError> {
        self.control.data_out(buf).await
    }

    async fn control_data_in(&mut self, data: &[u8], needs_zlp: bool) -> Result<(), EndpointDisabledError> {
        self.control.data_in(data, needs_zlp).await
    }

    async fn control_accept(&mut self) {
        self.control.accept().await
    }

    async fn control_reject(&mut self) {
        self.control.reject()
    }

    async fn control_accept_set_address(&mut self, addr: u8) {
        self.control
            .mutex
            .lock(|| self.instance.regs.dcfg().modify(|w| w.set_dad(addr)));
        // The core needs the status stage after the address change.
        self.control.accept().await
    }

    async fn endpoint_set_enabled(&mut self, ep_addr: EndpointAddress, enabled: bool) {
        let i = ep_addr.index();
        assert!(
            i < self.instance.state.endpoint_count(),
            "endpoint index {} out of range",
            i
        );
        let r = self.instance.regs;
        let st = self.instance.state.clone();
        let ep = &st.eps[i];
        let reset_toggle = ep
            .alloc(ep_addr.direction())
            .is_some_and(|a| matches!(a.ep_type, EndpointType::Bulk | EndpointType::Interrupt));

        match ep_addr.direction() {
            Direction::Out => {
                let stream = stream_ref(ep.out_stream.load(Ordering::Acquire));
                if !enabled {
                    if let Some(core) = stream {
                        st.mutex.lock(|| core.active.store(false, Ordering::Release));
                    }
                    if i != 0 {
                        self.disable_out(i).await;
                    }
                    st.mutex.lock(|| {
                        ep.out_len.store(NO_LEN, Ordering::Release);
                        ep.out_armed.store(false, Ordering::Release);
                        r.doepctl(i).modify(|w| w.set_usbaep(false));
                    });
                    ep.out_enabled.store(false, Ordering::Release);
                } else {
                    st.mutex.lock(|| {
                        r.doepctl(i).modify(|w| {
                            w.set_usbaep(true);
                            // A new configuration or alternate setting starts the toggle at DATA0.
                            if reset_toggle {
                                w.set_sd0pid_sevnfrm(true);
                            }
                        })
                    });
                    ep.out_enabled.store(true, Ordering::Release);
                    if i != 0 {
                        match stream {
                            Some(core) => self.start_out_stream(i, core),
                            // Wait for the first packet, as the slave-mode driver does.
                            None => st.mutex.lock(|| {
                                if !r.doepctl(i).read().epena() {
                                    let frame = ep
                                        .is_iso(Direction::Out)
                                        .then(|| r.dsts().read().fnsof().wrapping_add(1) & frame_mask(high_speed(r)));
                                    let addr = ep.out_buf.load(Ordering::Relaxed) as u32;
                                    arm_out_packet(r, ep, i, addr, ep.max_packet_size(Direction::Out), frame);
                                }
                            }),
                        }
                    }
                }
                ep.out_waker.wake();
                if let Some(core) = stream {
                    core.waker.wake();
                }
            }
            Direction::In => {
                let stream = stream_ref(ep.in_stream.load(Ordering::Acquire));
                if let Some(core) = stream {
                    st.mutex.lock(|| core.active.store(false, Ordering::Release));
                }
                // Also on enable: a transfer from before must not stay armed.
                self.disable_in(i).await;
                st.mutex.lock(|| {
                    r.diepctl(i).modify(|w| {
                        w.set_usbaep(enabled);
                        // NAK IN tokens until a transfer is armed.
                        w.set_snak(true);
                        if enabled && reset_toggle {
                            w.set_sd0pid_sevnfrm(true);
                        }
                    })
                });
                if let Some(a) = ep.alloc(Direction::In) {
                    flush_tx_fifo(r, a.tx_fifo);
                }
                ep.in_busy.store(false, Ordering::Release);
                ep.in_enabled.store(enabled, Ordering::Release);
                if enabled
                    && i != 0
                    && let Some(core) = stream
                {
                    self.start_in_stream(i, core);
                }
                ep.in_waker.wake();
                if let Some(core) = stream {
                    core.waker.wake();
                }
            }
        }
    }

    fn endpoint_is_enabled(&mut self, ep_addr: EndpointAddress) -> bool {
        let ep = &self.instance.state.eps[ep_addr.index()];
        match ep_addr.direction() {
            Direction::Out => ep.out_enabled.load(Ordering::Acquire),
            Direction::In => ep.in_enabled.load(Ordering::Acquire),
        }
    }

    async fn endpoint_set_stalled(&mut self, ep_addr: EndpointAddress, stalled: bool) {
        let st = self.instance.state.clone();
        set_stalled(
            self.instance.regs,
            &st,
            ep_addr.index(),
            ep_addr.direction(),
            stalled,
            &st.bus.seq_waker,
        )
        .await
    }

    fn endpoint_is_stalled(&mut self, ep_addr: EndpointAddress) -> bool {
        is_stalled(self.instance.regs, ep_addr.index(), ep_addr.direction())
    }

    async fn enable(&mut self) {
        self.init_device();
    }

    async fn disable(&mut self) {
        self.deinit_device();
    }

    async fn remote_wakeup(&mut self) -> Result<(), Unsupported> {
        #[cfg(feature = "embassy-time")]
        {
            let r = self.instance.regs;
            self.set_clock_gating(false);
            // USB 2.0 §7.1.7.7: 1 to 15 ms of resume signaling.
            r.dctl().modify(|w| w.set_rwusig(true));
            embassy_time::Timer::after_millis(10).await;
            r.dctl().modify(|w| w.set_rwusig(false));
            Ok(())
        }

        #[cfg(not(feature = "embassy-time"))]
        {
            Err(Unsupported)
        }
    }
}

/// Sets or clears the STALL handshake of an endpoint. Stops an IN transfer in progress first.
async fn set_stalled<M: SharedRawMutex>(
    r: Otg,
    st: &State<'_, M>,
    i: usize,
    dir: Direction,
    stalled: bool,
    waker: &AtomicWaker,
) {
    let ep = &st.eps[i];
    // Clearing a halt sets the data toggle to DATA0 (USB 2.0 §9.4.5).
    let reset_toggle = !stalled
        && ep
            .alloc(dir)
            .is_some_and(|a| matches!(a.ep_type, EndpointType::Bulk | EndpointType::Interrupt));
    match dir {
        Direction::Out => {
            st.mutex.lock(|| {
                r.doepctl(i).modify(|w| {
                    w.set_stall(stalled);
                    if reset_toggle {
                        w.set_sd0pid_sevnfrm(true);
                    }
                })
            });
            ep.out_waker.wake();
        }
        Direction::In => {
            if stalled {
                stop_in(r, st, i, waker).await;
            }
            st.mutex.lock(|| {
                r.diepctl(i).modify(|w| {
                    w.set_stall(stalled);
                    if reset_toggle {
                        w.set_sd0pid_sevnfrm(true);
                    }
                })
            });
            ep.in_waker.wake();
        }
    }
}

fn is_stalled(r: Otg, i: usize, dir: Direction) -> bool {
    match dir {
        Direction::Out => r.doepctl(i).read().stall(),
        Direction::In => r.diepctl(i).read().stall(),
    }
}

// ---------------------------------------------------------------------------------------------
// Control pipe

struct ControlPipe<'d, M = CriticalSectionRawMutex>
where
    M: SharedRawMutex,
{
    max_packet_size: u16,
    regs: Otg,
    cp: &'d ControlState,
    ep_in: Endpoint<'d, In, M>,
    ep_out: Endpoint<'d, Out, M>,
    mutex: M,
    /// Whether VBUS removal is reported as `Event::PowerRemoved`.
    power_events: bool,
}

impl<'d, M> ControlPipe<'d, M>
where
    M: SharedRawMutex,
{
    /// Arms EP0 OUT. With `cnak`, for a data or status stage; without, only for a SETUP: setting
    /// CNAK otherwise can lock up the DMA controller when the host sends the data stage of the
    /// next transfer.
    fn arm_ep0_out(&self, cnak: bool) {
        self.program_ep0_out(cnak, false);
    }

    /// [`Self::arm_ep0_out`]. With `force`, also when EPENA is still set, as after a bus reset:
    /// the DMA address and the SETUP count must start over then.
    fn program_ep0_out(&self, cnak: bool, force: bool) {
        let r = self.regs;
        let ep = self.ep_out.state;
        let mps = self.max_packet_size;
        self.mutex.lock(|| {
            if !force && r.doepctl(0).read().epena() {
                if cnak {
                    r.doepctl(0).modify(|w| w.set_cnak(true));
                }
                return;
            }
            r.doeptsiz(0).write(|w| {
                w.set_rxdpid_stupcnt(SETUP_COUNT);
                w.set_pktcnt(1);
                w.set_xfrsiz(u32::from(mps));
            });
            r.doepdma(0).write_value(ep.out_buf.load(Ordering::Relaxed) as u32);
            ep.out_xfrsiz.store(mps, Ordering::Relaxed);
            ep.out_len.store(NO_LEN, Ordering::Release);
            ep.out_armed.store(true, Ordering::Release);
            r.doepctl(0).modify(|w| {
                w.set_epena(true);
                if cnak {
                    w.set_cnak(true);
                }
            });
        });
    }

    /// Arms EP0 IN with `len` bytes of its DMA buffer. The NAK is cleared on its own, not together
    /// with EPENA, as Zephyr does on this core.
    fn arm_ep0_in(&self, len: u16) {
        let r = self.regs;
        let ep = self.ep_in.state;
        self.mutex.lock(|| {
            if r.diepctl(0).read().naksts() {
                r.diepctl(0).modify(|w| {
                    w.set_epena(false);
                    w.set_cnak(true);
                });
            }
            r.dieptsiz(0).write(|w| {
                w.set_pktcnt(1);
                w.set_xfrsiz(u32::from(len));
            });
            r.diepdma(0).write_value(ep.in_buf.load(Ordering::Relaxed) as u32);
            ep.in_busy.store(true, Ordering::Release);
            r.diepctl(0).modify(|w| w.set_epena(true));
        });
    }

    /// Takes the SETUP that STUP reported, and arms EP0 OUT for what comes next: the data stage of
    /// a control write, the status stage of a control read, or only the next SETUP.
    fn take_setup(&mut self) -> Option<[u8; 8]> {
        let cp = self.cp;
        let ep0_out = self.ep_out.state;
        let data = self.mutex.lock(|| {
            if !cp.setup_ready.load(Ordering::Acquire) {
                return None;
            }
            let mut data = [0; 8];
            data[0..4].copy_from_slice(&cp.setup_data[0].load(Ordering::Relaxed).to_ne_bytes());
            data[4..8].copy_from_slice(&cp.setup_data[1].load(Ordering::Relaxed).to_ne_bytes());
            cp.setup_ready.store(false, Ordering::Release);
            cp.setup_pending.store(false, Ordering::Release);
            ep0_out.out_len.store(NO_LEN, Ordering::Release);
            Some(data)
        })?;
        let device_to_host = data[0] & 0x80 != 0;
        let length = u16::from_le_bytes([data[6], data[7]]);
        cp.out_remaining
            .store(if device_to_host { 0 } else { length }, Ordering::Release);
        self.arm_ep0_out(length > 0);
        trace!("SETUP received: {:?}", crate::fmt::Bytes(&data));
        Some(data)
    }

    async fn data_out(&mut self, buf: &mut [u8]) -> Result<usize, EndpointError> {
        let mps = self.max_packet_size;
        let ep = self.ep_out.state;
        let len = self
            .abortable(poll_fn(|cx| {
                ep.out_waker.register(cx.waker());
                let (armed, len) = ep.out_state();
                if len != NO_LEN {
                    ep.out_len.store(NO_LEN, Ordering::Release);
                    let n = usize::from(len);
                    if n > buf.len() {
                        return Poll::Ready(Err(EndpointError::BufferOverflow));
                    }
                    // SAFETY: the core has written the packet; the buffer is ours until the next arm.
                    let src =
                        unsafe { core::slice::from_raw_parts(ep.out_buf.load(Ordering::Relaxed) as *const u8, n) };
                    buf[..n].copy_from_slice(src);
                    return Poll::Ready(Ok(len));
                }
                if !armed {
                    self.arm_ep0_out(true);
                }
                Poll::Pending
            }))
            .await?;
        let remaining = self.cp.out_remaining.load(Ordering::Acquire).saturating_sub(len);
        self.cp.out_remaining.store(remaining, Ordering::Release);
        // More data comes only after a full packet.
        self.arm_ep0_out(remaining > 0 && len == mps);
        Ok(usize::from(len))
    }

    /// Sends one packet on EP0 IN and waits until the host has collected it.
    async fn send_ep0_in(&self, packet: &[u8]) -> Result<(), EndpointDisabledError> {
        let ep_in = self.ep_in.state;
        // SAFETY: EP0 IN is idle, so its DMA buffer is ours.
        unsafe { copy_to_words(ep_in.in_buf.load(Ordering::Relaxed), packet) };
        self.arm_ep0_in(packet.len() as u16);
        self.abortable(poll_fn(|cx| {
            ep_in.in_waker.register(cx.waker());
            if !ep_in.in_busy.load(Ordering::Acquire) {
                Poll::Ready(Ok(()))
            } else {
                Poll::Pending
            }
        }))
        .await
    }

    async fn data_in(&mut self, data: &[u8], needs_zlp: bool) -> Result<(), EndpointDisabledError> {
        let mps = usize::from(self.max_packet_size);
        let ep_out = self.ep_out.state;

        // The data in max-size packets; a ZLP for no data, and after a last full packet if asked.
        let mut offset = 0;
        let mut zlp = data.is_empty() || (needs_zlp && data.len().is_multiple_of(mps));
        while offset < data.len() || zlp {
            let len = (data.len() - offset).min(mps);
            if len == 0 {
                zlp = false;
            }
            self.send_ep0_in(&data[offset..offset + len]).await?;
            offset += len;
        }

        // The status stage: a zero-length OUT packet. EP0 OUT is armed with CNAK since the SETUP.
        let result = self
            .abortable(poll_fn(|cx| {
                ep_out.out_waker.register(cx.waker());
                let (armed, len) = ep_out.out_state();
                if len != NO_LEN {
                    ep_out.out_len.store(NO_LEN, Ordering::Release);
                    return Poll::Ready(if len == 0 { Ok(()) } else { Err(EndpointDisabledError) });
                }
                if !armed {
                    self.arm_ep0_out(true);
                }
                Poll::Pending
            }))
            .await;
        self.arm_ep0_out(false);
        result
    }

    async fn accept(&mut self) {
        // EP0 OUT waits for the next SETUP.
        self.arm_ep0_out(false);
        let _ = self.send_ep0_in(&[]).await;
    }

    fn reject(&mut self) {
        let r = self.regs;
        self.mutex.lock(|| {
            r.diepctl(0).modify(|w| w.set_stall(true));
            r.doepctl(0).modify(|w| w.set_stall(true));
        });
    }

    /// Runs a control stage until it completes, or until a new SETUP, a bus reset or suspend, or
    /// the loss of VBUS ends it.
    async fn abortable<T, E: From<EndpointDisabledError>>(
        &self,
        stage: impl Future<Output = Result<T, E>>,
    ) -> Result<T, E> {
        let r = self.regs;
        let cp = self.cp;
        let ep0_out = self.ep_out.state;
        let power_events = self.power_events;
        let mut stage = pin!(stage);
        poll_fn(|cx| {
            ep0_out.out_waker.register(cx.waker());
            let ints = r.gintsts().read();
            if cp.setup_pending.load(Ordering::Acquire)
                || ints.usbrst()
                || ints.usbsusp()
                || (power_events && ints.otgint() && r.gotgint().read().sedet())
            {
                return Poll::Ready(Err(EndpointDisabledError.into()));
            }
            stage.as_mut().poll(cx)
        })
        .await
    }
}

/// Copies `src` into the word buffer at `dst`.
///
/// # Safety
///
/// `dst` must point to a word-aligned buffer of at least `src.len()` bytes that nothing else uses.
unsafe fn copy_to_words(dst: *mut u32, src: &[u8]) {
    unsafe { core::ptr::copy_nonoverlapping(src.as_ptr(), dst as *mut u8, src.len()) };
}

// ---------------------------------------------------------------------------------------------
// Endpoints

/// USB endpoint on buffer DMA.
pub struct Endpoint<'d, D, M = CriticalSectionRawMutex>
where
    M: SharedRawMutex,
{
    _phantom: PhantomData<D>,
    regs: Otg,
    info: EndpointInfo,
    state: &'d EpState,
    mutex: M,
}

impl<'d, D, M> Endpoint<'d, D, M>
where
    M: SharedRawMutex,
{
    fn max_packet_size(&self) -> u16 {
        self.state.max_packet_size(self.info.addr.direction())
    }
}

impl<'d, M> Endpoint<'d, Out, M>
where
    M: SharedRawMutex,
{
    /// Turns this isochronous OUT endpoint into a stream: from now on the interrupt handler
    /// receives each packet into `ring` and arms the endpoint again at once. The slots must hold
    /// the endpoint's packets at the top speed; at a speed whose packets don't fit, the stream
    /// doesn't start.
    ///
    /// Call it before the host enables the endpoint, i.e. before the USB device runs.
    pub fn into_iso_stream<const N: usize, const WORDS: usize>(
        self,
        ring: &'static IsoRing<N, WORDS>,
    ) -> IsoOutStream<'d> {
        assert!(
            self.info.ep_type == EndpointType::Isochronous,
            "only an isochronous endpoint can stream"
        );
        assert!(
            !self.state.out_enabled.load(Ordering::Acquire),
            "attach the stream before the host enables the endpoint"
        );
        // The slots hold packets at the top speed; at another speed `start_*_stream` checks again.
        let mps = self.info.max_packet_size;
        let core = ring.bind(self.info.interval, mps, Underrun::Zlp);
        self.state
            .out_stream
            .store(core as *const StreamCore as *mut StreamCore, Ordering::Release);
        IsoOutStream { core, ep: self.state }
    }
}

impl<'d, M> Endpoint<'d, In, M>
where
    M: SharedRawMutex,
{
    /// Turns this isochronous IN endpoint into a stream: from now on the interrupt handler sends
    /// each packet from `ring` and arms the next one at once. `underrun` says what goes out when
    /// the ring is empty. The slots must hold the endpoint's packets at the top speed; at a speed
    /// whose packets don't fit, the stream doesn't start.
    ///
    /// Call it before the host enables the endpoint, i.e. before the USB device runs.
    pub fn into_iso_stream<const N: usize, const WORDS: usize>(
        self,
        ring: &'static IsoRing<N, WORDS>,
        underrun: Underrun,
    ) -> IsoInStream<'d> {
        assert!(
            self.info.ep_type == EndpointType::Isochronous,
            "only an isochronous endpoint can stream"
        );
        assert!(
            !self.state.in_enabled.load(Ordering::Acquire),
            "attach the stream before the host enables the endpoint"
        );
        // The slots hold packets at the top speed; at another speed `start_*_stream` checks again.
        let mps = self.info.max_packet_size;
        let core = ring.bind(self.info.interval, mps, underrun);
        self.state
            .in_stream
            .store(core as *const StreamCore as *mut StreamCore, Ordering::Release);
        IsoInStream { core, ep: self.state }
    }
}

impl<'d, M> embassy_usb_driver::Endpoint for Endpoint<'d, In, M>
where
    M: SharedRawMutex,
{
    fn info(&self) -> EndpointInfo {
        let mut info = self.info;
        info.max_packet_size = self.max_packet_size();
        info
    }

    async fn wait_enabled(&mut self) {
        let ep = self.state;
        poll_fn(|cx| {
            ep.in_waker.register(cx.waker());
            if ep.in_enabled.load(Ordering::Acquire) {
                Poll::Ready(())
            } else {
                Poll::Pending
            }
        })
        .await
    }

    fn is_enabled(&self) -> bool {
        self.state.in_enabled.load(Ordering::Acquire)
    }

    async fn set_stalled(&mut self, stalled: bool) {
        set_endpoint_stalled_in(self.regs, &self.mutex, self.state, self.info.addr.index(), stalled).await;
    }

    fn is_stalled(&self) -> bool {
        is_stalled(self.regs, self.info.addr.index(), Direction::In)
    }
}

impl<'d, M> embassy_usb_driver::Endpoint for Endpoint<'d, Out, M>
where
    M: SharedRawMutex,
{
    fn info(&self) -> EndpointInfo {
        let mut info = self.info;
        info.max_packet_size = self.max_packet_size();
        info
    }

    async fn wait_enabled(&mut self) {
        let ep = self.state;
        poll_fn(|cx| {
            ep.out_waker.register(cx.waker());
            if ep.out_enabled.load(Ordering::Acquire) {
                Poll::Ready(())
            } else {
                Poll::Pending
            }
        })
        .await
    }

    fn is_enabled(&self) -> bool {
        self.state.out_enabled.load(Ordering::Acquire)
    }

    async fn set_stalled(&mut self, stalled: bool) {
        let r = self.regs;
        let i = self.info.addr.index();
        let reset_toggle = !stalled && matches!(self.info.ep_type, EndpointType::Bulk | EndpointType::Interrupt);
        self.mutex.lock(|| {
            r.doepctl(i).modify(|w| {
                w.set_stall(stalled);
                if reset_toggle {
                    w.set_sd0pid_sevnfrm(true);
                }
            })
        });
        self.state.out_waker.wake();
    }

    fn is_stalled(&self) -> bool {
        is_stalled(self.regs, self.info.addr.index(), Direction::Out)
    }
}

/// [`set_stalled`] for an IN endpoint from its own task: waits on the endpoint's waker.
async fn set_endpoint_stalled_in<M: SharedRawMutex>(r: Otg, mutex: &M, ep: &EpState, i: usize, stalled: bool) {
    let reset_toggle = !stalled
        && ep
            .alloc(Direction::In)
            .is_some_and(|a| matches!(a.ep_type, EndpointType::Bulk | EndpointType::Interrupt));
    if stalled {
        let started = mutex.lock(|| {
            if !r.diepctl(i).read().epena() {
                return false;
            }
            ep.in_seq.store(SEQ_DISABLE, Ordering::Release);
            r.diepctl(i).modify(|w| w.set_snak(true));
            true
        });
        if started {
            poll_fn(|cx| {
                ep.in_waker.register(cx.waker());
                if ep.in_seq.load(Ordering::Acquire) == SEQ_DONE || bus_event_pending(r) {
                    Poll::Ready(())
                } else {
                    Poll::Pending
                }
            })
            .await;
            ep.in_seq.store(SEQ_IDLE, Ordering::Release);
        }
    }
    mutex.lock(|| {
        r.diepctl(i).modify(|w| {
            w.set_stall(stalled);
            if reset_toggle {
                w.set_sd0pid_sevnfrm(true);
            }
        })
    });
    ep.in_waker.wake();
}

impl<'d, M> embassy_usb_driver::EndpointOut for Endpoint<'d, Out, M>
where
    M: SharedRawMutex,
{
    async fn read_transfer(&mut self, buf: &mut [u8]) -> Result<usize, EndpointError> {
        let r = self.regs;
        let ep = self.state;
        let i = self.info.addr.index();
        let iso = self.info.ep_type == EndpointType::Isochronous;
        let mps = usize::from(self.max_packet_size());
        let mut n = 0;
        loop {
            let len = poll_fn(|cx| {
                ep.out_waker.register(cx.waker());
                if !ep.out_enabled.load(Ordering::Acquire) {
                    return Poll::Ready(Err(EndpointError::Disabled));
                }
                let (armed, len) = ep.out_state();
                if len != NO_LEN {
                    return Poll::Ready(Ok(usize::from(len)));
                }
                if !armed {
                    self.mutex.lock(|| {
                        if !r.doepctl(i).read().epena() {
                            let frame =
                                iso.then(|| r.dsts().read().fnsof().wrapping_add(1) & frame_mask(high_speed(r)));
                            arm_out_packet(r, ep, i, ep.out_buf.load(Ordering::Relaxed) as u32, mps as u16, frame);
                        }
                    });
                }
                Poll::Pending
            })
            .await?;

            let fits = len <= buf.len() - n;
            if fits {
                // SAFETY: the core has written the packet; the buffer is ours until the next arm.
                let src = unsafe { core::slice::from_raw_parts(ep.out_buf.load(Ordering::Relaxed) as *const u8, len) };
                buf[n..n + len].copy_from_slice(src);
                n += len;
            }
            // Release the buffer and wait for the next packet, as the slave-mode driver does.
            self.mutex.lock(|| {
                ep.out_len.store(NO_LEN, Ordering::Release);
                if ep.out_enabled.load(Ordering::Acquire) && !r.doepctl(i).read().epena() {
                    let frame = iso.then(|| r.dsts().read().fnsof().wrapping_add(1) & frame_mask(high_speed(r)));
                    arm_out_packet(r, ep, i, ep.out_buf.load(Ordering::Relaxed) as u32, mps as u16, frame);
                }
            });
            if !fits {
                return Err(EndpointError::BufferOverflow);
            }
            if iso || len < mps || n == buf.len() {
                return Ok(n);
            }
        }
    }
}

impl<'d, M> embassy_usb_driver::EndpointIn for Endpoint<'d, In, M>
where
    M: SharedRawMutex,
{
    async fn write_transfer(&mut self, buf: &[u8], needs_zlp: bool) -> Result<(), EndpointError> {
        let r = self.regs;
        let ep = self.state;
        let i = self.info.addr.index();
        let iso = self.info.ep_type == EndpointType::Isochronous;
        let mps = usize::from(self.max_packet_size());
        if iso && buf.len() > mps {
            return Err(EndpointError::BufferOverflow);
        }
        let zlp = !iso && needs_zlp && !buf.is_empty() && buf.len().is_multiple_of(mps);

        let mut offset = 0;
        loop {
            let len = (buf.len() - offset).min(mps);
            // Wait for the previous packet.
            poll_fn(|cx| {
                ep.in_waker.register(cx.waker());
                if !ep.in_enabled.load(Ordering::Acquire) {
                    Poll::Ready(Err(EndpointError::Disabled))
                } else if !ep.in_busy.load(Ordering::Acquire) {
                    Poll::Ready(Ok(()))
                } else {
                    Poll::Pending
                }
            })
            .await?;
            // SAFETY: the endpoint is idle, so its DMA buffer is ours.
            unsafe { copy_to_words(ep.in_buf.load(Ordering::Relaxed), &buf[offset..offset + len]) };
            self.mutex.lock(|| {
                let frame = iso.then(|| r.dsts().read().fnsof().wrapping_add(1) & frame_mask(high_speed(r)));
                if iso {
                    ep.iso_in_interval.store(1, Ordering::Relaxed);
                }
                arm_in_packet(r, ep, i, ep.in_buf.load(Ordering::Relaxed) as u32, len as u16, frame);
            });
            // Wait until the host has collected it.
            poll_fn(|cx| {
                ep.in_waker.register(cx.waker());
                if !ep.in_busy.load(Ordering::Acquire) {
                    Poll::Ready(Ok(()))
                } else if !ep.in_enabled.load(Ordering::Acquire) {
                    Poll::Ready(Err(EndpointError::Disabled))
                } else {
                    Poll::Pending
                }
            })
            .await?;
            offset += len;
            if offset >= buf.len() {
                break;
            }
        }
        if zlp {
            self.mutex
                .lock(|| arm_in_packet(r, ep, i, ep.in_buf.load(Ordering::Relaxed) as u32, 0, None));
            poll_fn(|cx| {
                ep.in_waker.register(cx.waker());
                if !ep.in_busy.load(Ordering::Acquire) {
                    Poll::Ready(Ok(()))
                } else if !ep.in_enabled.load(Ordering::Acquire) {
                    Poll::Ready(Err(EndpointError::Disabled))
                } else {
                    Poll::Pending
                }
            })
            .await?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use embassy_usb_driver::{Driver as _, EndpointConfig};

    use super::*;

    fn instance<'d>(state: State<'d>) -> OtgInstance<'d> {
        OtgInstance {
            // The tests below touch no register.
            regs: unsafe { Otg::from_ptr(core::ptr::null_mut()) },
            state,
            fifo_depth_words: 3040,
            phy_type: PhyType::InternalHighSpeed,
            extra_rx_fifo_words: 256,
            tx_fifo_count: 16,
            hclk_gating: false,
            calculate_trdt_fn: |_| 0,
        }
    }

    #[test]
    fn a_packet_between_the_two_reads_is_not_taken_for_an_idle_endpoint() {
        let ep = EpState::new();
        assert_eq!(ep.out_state(), (false, NO_LEN));
        ep.out_armed.store(true, Ordering::Release);
        let (armed, len) = ep.out_state_with(|| {
            // What the interrupt handler does for a received packet.
            ep.out_armed.store(false, Ordering::Release);
            ep.out_len.store(2, Ordering::Release);
        });
        assert!(armed || len != NO_LEN, "the caller would arm again and lose the packet");
        assert_eq!(ep.out_state(), (false, 2));
    }

    #[test]
    fn dma_buffers_are_word_aligned_and_ep0_out_takes_three_setups() {
        let storage = StateStorage::<4>::new(CriticalSectionRawMutex::new());
        let state = storage.as_state();
        let mut buf = [0u8; 256];
        // An unaligned start: the driver skips to the next word.
        let mut driver = Driver::new(&mut buf[1..], instance(state.clone()), Config::default());
        let config = EndpointConfig::new(
            None,
            EndpointType::Isochronous,
            42,
            EndpointInterval::from_microframes(1),
        );
        let out = driver.alloc_endpoint_out(&config).unwrap();
        let inp = driver.alloc_endpoint_in(&config).unwrap();
        assert_eq!(out.info.addr.index(), 1);
        assert_eq!(inp.info.addr.index(), 1);
        let _bus = driver.start(8);

        let ep0 = &state.eps[0];
        let ep1 = &state.eps[1];
        for p in [&ep0.out_buf, &ep0.in_buf, &ep1.out_buf, &ep1.in_buf] {
            let p = p.load(Ordering::Relaxed) as usize;
            assert_ne!(p, 0);
            assert_eq!(p % 4, 0);
        }
        let ep1_out = ep1.out_buf.load(Ordering::Relaxed) as usize;
        let ep1_in = ep1.in_buf.load(Ordering::Relaxed) as usize;
        let ep0_out = ep0.out_buf.load(Ordering::Relaxed) as usize;
        let ep0_in = ep0.in_buf.load(Ordering::Relaxed) as usize;
        // 42 bytes take 11 words; EP0 OUT takes 24 bytes for three SETUPs even at 8 byte packets.
        assert_eq!(ep1_in - ep1_out, 44);
        assert_eq!(ep0_out - ep1_in, 44);
        assert_eq!(ep0_in - ep0_out, 24);
    }

    #[test]
    fn allocation_fails_when_the_dma_buffer_is_full() {
        let storage = StateStorage::<4>::new(CriticalSectionRawMutex::new());
        let mut buf = [0u8; 100];
        let mut driver = Driver::new(&mut buf[..], instance(storage.as_state()), Config::default());
        let config = EndpointConfig::new(None, EndpointType::Bulk, 64, EndpointInterval::NONE);
        assert!(driver.alloc_endpoint_out(&config).is_ok());
        assert!(driver.alloc_endpoint_in(&config).is_err());
    }

    #[test]
    fn frames_wrap_around_the_counter() {
        let mask = frame_mask(true);
        // Handled in the frame of the packet, or in the next one.
        assert_eq!(event_frame(10, false, mask), 10);
        assert_eq!(event_frame(11, false, mask), 10);
        assert_eq!(event_frame(0, true, mask), mask);
        // Armed for the current frame, for a later one, or for one that passed.
        assert!(!frame_passed(5, 5, 1, mask));
        assert!(!frame_passed(6, 5, 1, mask));
        assert!(!frame_passed(13, 5, 8, mask));
        assert!(frame_passed(4, 5, 8, mask));
        assert!(!frame_passed(2, mask - 2, 8, mask));
        assert!(frame_passed(mask, 0, 1, mask));
    }

    #[test]
    fn repeat_keeps_the_last_packet() {
        assert!(!release_sent(Underrun::Repeat, 1));
        assert!(release_sent(Underrun::Repeat, 2));
        assert!(release_sent(Underrun::Silence(36), 1));
        assert!(release_sent(Underrun::Zlp, 1));
    }

    #[test]
    fn in_stream_fills_and_out_stream_drains_the_ring() {
        let ep: &'static EpState = Box::leak(Box::new(EpState::new()));
        let ring: &'static IsoRing<4, 2> = Box::leak(Box::new(IsoRing::new()));
        let core = ring.bind(EndpointInterval::from_microframes(1), 8, Underrun::Silence(8));
        let mut tx = IsoInStream { core, ep };
        assert_eq!(tx.free(), 4);
        for n in 0..4u8 {
            assert!(tx.send(|b| {
                b[0] = n;
                1
            }));
        }
        assert!(!tx.send(|_| 1));
        assert_eq!(tx.free(), 0);
        // The interrupt handler sends the oldest packet and releases its slot.
        assert_eq!(core.len_cell(0).load(Ordering::Relaxed), 1);
        assert_eq!(unsafe { *(core.slot_ptr(0) as *const u8) }, 0);
        core.tail.store(1, Ordering::Release);
        assert_eq!(tx.free(), 1);
        assert!(tx.send(|b| b.len()));
        assert_eq!(core.len_cell(0).load(Ordering::Relaxed), 8);

        let ring: &'static IsoRing<2, 2> = Box::leak(Box::new(IsoRing::new()));
        let core = ring.bind(EndpointInterval::from_microframes(1), 8, Underrun::Zlp);
        let mut rx = IsoOutStream { core, ep };
        assert!(rx.recv(|_, _| ()).is_none());
        // The interrupt handler stores a packet of 3 bytes from frame 77.
        unsafe { core::ptr::copy_nonoverlapping([1u8, 2, 3].as_ptr(), core.slot_ptr(0) as *mut u8, 3) };
        core.len_cell(0).store(3, Ordering::Relaxed);
        core.frame_cell(0).store(77, Ordering::Relaxed);
        core.head.store(1, Ordering::Release);
        assert_eq!(rx.available(), 1);
        assert_eq!(rx.recv(|data, frame| (data.to_vec(), frame)), Some((vec![1, 2, 3], 77)));
        assert_eq!(rx.available(), 0);
    }

    #[test]
    fn a_new_in_stream_does_not_send_packets_of_the_one_before() {
        let ep: &'static EpState = Box::leak(Box::new(EpState::new()));
        for (underrun, left) in [(Underrun::Silence(8), 0), (Underrun::Zlp, 0), (Underrun::Repeat, 4)] {
            let ring: &'static IsoRing<4, 2> = Box::leak(Box::new(IsoRing::new()));
            let core = ring.bind(EndpointInterval::from_microframes(1), 8, underrun);
            let mut tx = IsoInStream { core, ep };
            while tx.send(|b| b.len()) {}
            core.drop_stale();
            assert_eq!(core.fill(), left);
            // The next packet goes behind what is left.
            assert_eq!(tx.send(|_| 3), left == 0);
        }
    }

    #[test]
    #[should_panic(expected = "power of two")]
    fn ring_size_must_be_a_power_of_two() {
        let ring: &'static IsoRing<3, 2> = Box::leak(Box::new(IsoRing::new()));
        ring.bind(EndpointInterval::from_microframes(1), 8, Underrun::Zlp);
    }
}
