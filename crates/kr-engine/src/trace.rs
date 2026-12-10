#[cfg(not(miri))]
use std::time::Instant;

pub const TRACE_RING_CAP: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum TraceStage {
    QueryStart = 0,
    AllowedSet = 1,
    Analyze = 2,
    Lexical = 3,
    Dense = 4,
    Fusion = 5,
    Pack = 6,
    CandidateMerge = 7,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TraceEvent {
    pub timestamp_ns: u64,
    pub stage: u16,
    pub a: u32,
    pub b: u32,
}

pub struct TraceRing {
    #[cfg(not(miri))]
    origin: Instant,
    events: Vec<TraceEvent>,
    head: usize,
    len: usize,
    pub enabled: bool,
}

impl Default for TraceRing {
    fn default() -> Self {
        Self::new()
    }
}

impl TraceRing {
    pub fn new() -> Self {
        Self {
            #[cfg(not(miri))]
            origin: Instant::now(),
            events: vec![TraceEvent::default(); TRACE_RING_CAP],
            head: 0,
            len: 0,
            enabled: true,
        }
    }

    #[inline]
    fn now_ns(&self) -> u64 {
        #[cfg(not(miri))]
        {
            self.origin.elapsed().as_nanos() as u64
        }
        #[cfg(miri)]
        {
            0
        }
    }

    #[inline]
    pub fn record(&mut self, stage: TraceStage, a: u32, b: u32) {
        if !self.enabled {
            return;
        }
        let ts = self.now_ns();
        if let Some(slot) = self.events.get_mut(self.head) {
            *slot = TraceEvent {
                timestamp_ns: ts,
                stage: stage as u16,
                a,
                b,
            };
        }
        self.head = (self.head + 1) & (TRACE_RING_CAP - 1);
        if self.len < TRACE_RING_CAP {
            self.len += 1;
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    pub fn recent(&self, out: &mut Vec<TraceEvent>) {
        out.clear();
        let start = if self.len < TRACE_RING_CAP {
            0
        } else {
            self.head
        };
        for i in 0..self.len {
            let idx = (start + i) & (TRACE_RING_CAP - 1);
            if let Some(&ev) = self.events.get(idx) {
                out.push(ev);
            }
        }
    }
}
