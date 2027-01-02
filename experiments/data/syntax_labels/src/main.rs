//! Offline training labels: which attack languages parse in each value, and where. `syntax-labels DATA LENGTHS OUT`
use std::sync::atomic::{AtomicUsize, Ordering};
use wafi_semantic::{Config, Engine, Tier};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let lens: Vec<usize> = std::fs::read(&a[2]).unwrap().chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as usize).collect();
    let mut starts = Vec::with_capacity(lens.len());
    let mut at = 0;
    for n in &lens {
        starts.push(at);
        at += n;
    }
    assert_eq!(at, data.len());
    let next = AtomicUsize::new(0);
    let parts: Vec<Vec<(usize, [u32; 3])>> = std::thread::scope(|s| {
        let all: Vec<_> = (0..28)
            .map(|_| {
                s.spawn(|| {
                    let engine = Engine::new(Config::default().with_decode().with_max_work_bytes(4 << 20));
                    let mut out = Vec::new();
                    loop {
                        let from = next.fetch_add(512, Ordering::Relaxed);
                        if from >= lens.len() {
                            return out;
                        }
                        for i in from..(from + 512).min(lens.len()) {
                            let mut y = [0u32; 3];
                            let mut best = Tier::Low;
                            for f in engine.analyze(&data[starts[i]..starts[i] + lens[i]]) {
                                if f.finding.is_over_budget() {
                                    continue;
                                }
                                y[0] |= 1 << f.language as u32;
                                if f.finding.tier == Tier::High {
                                    y[0] |= 1 << (13 + f.language as u32);
                                }
                                if let Some(r) = f.raw_span.filter(|_| f.finding.tier > best) {
                                    best = f.finding.tier;
                                    y[1] = r.start as u32;
                                    y[2] = r.end as u32;
                                }
                            }
                            out.push((i, y));
                        }
                    }
                })
            })
            .collect();
        all.into_iter().map(|t| t.join().unwrap()).collect()
    });
    let mut flat = vec![0u8; lens.len() * 12];
    for (i, y) in parts.into_iter().flatten() {
        for (k, v) in y.iter().enumerate() {
            flat[i * 12 + k * 4..][..4].copy_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(&a[3], flat).unwrap();
}
