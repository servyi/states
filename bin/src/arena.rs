//! A custom container NOT based on Box: an arena. States live in
//! raw std::alloc allocations registered in a global registry; the
//! container is an index. The container's unsafe is the standard
//! data-structure-author kind (alloc + fat-pointer plumbing); the
//! states and the driver are plain client code.
//!
//! The erased objects are CELLS — the `PersistentCell<...>: Trait`
//! trick: `CellSave` (the erased trait, with `HandleAble` as its
//! supertrait so the vtable carries `box_innerhandle`) is implemented
//! FOR `PersistentCell<T>`, not for the nodes. The mint's dispatch
//! receiver is therefore the cell — `InnerHandle<PersistentCell<T>>`
//! — which is the custom-container case: for containers that are not
//! boxes, the cell is what the handle mints over.

#![feature(unsize)]

use std::alloc::{Layout, alloc};
use std::marker::Unsize;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use hslib::{AsPtr, Checkpointer, PersistentCell, HandleAble, InnerHandle, OuterHandle, independent_task_root};

/// the drive vocabulary (the V of the protocol)
trait Trait: Send {
    fn step(&mut self);
    fn observe(&mut self) -> String;
}

/// the NODE-level save vocabulary (what the cells forward to)
trait SaveAble: Send {
    fn save(&self) -> String;
}

/// the ERASED trait — implemented FOR THE CELL (`PersistentCell<...>:
/// Trait`), the objects behind the `dyn` being cells. The `HandleAble`
/// supertrait is what puts `box_innerhandle` into the vtable: the
/// mint dispatches through `K::Target = dyn CellSave` directly.
trait CellSave: HandleAble<dyn Trait> {
    fn save(&self) -> String;
}

impl<T: SaveAble> CellSave for PersistentCell<T>
where
    InnerHandle<PersistentCell<T>>: Unsize<dyn Trait>,
{
    fn save(&self) -> String {
        // fully qualified on the NODE, reached through the cell's
        // Deref — not this impl (that would recurse)
        SaveAble::save(&**self)
    }
}

/// the erased fat pointer, stored as its two components (read back
/// through the transmute in `fat` — the dead_code lint can't see
/// through those)
#[allow(dead_code)]
#[derive(Clone, Copy)]
struct Erased {
    data: *mut (),
    vtable: *const (),
}
// SAFETY: the pointees are cells over states (T: SaveAble: Send); the
// raw crosses threads exactly as a Box<dyn ...> payload would.
unsafe impl Send for Erased {}

static ARENA: Mutex<Vec<Erased>> = Mutex::new(Vec::new());

/// proof the container's derefs are actually exercised (the mint path
/// goes through deref_mut again in the no-as_ptr shape)
static DEREF_MUT_CALLS: AtomicUsize = AtomicUsize::new(0);
static DEREF_CALLS: AtomicUsize = AtomicUsize::new(0);

/// the container: an index into the arena. Sized, Copy, Send.
#[derive(Clone, Copy)]
struct ArenaSlot {
    idx: usize,
}

impl ArenaSlot {
    /// allocate the state's storage with std::alloc (no Box), write
    /// it CELL-COVERED, register the erased fat pointer. Entries are
    /// never removed — the "do not get rid of the returned pointer"
    /// obligation. The cell is layout-identical to its content, so
    /// `Layout::for_value(&val)` sizes the cell too; adopting the
    /// allocation as a boxed cell and erasing it is one coercion.
    fn new<T: SaveAble + 'static>(val: T) -> ArenaSlot
    where
        InnerHandle<PersistentCell<T>>: Unsize<dyn Trait>,
    {
        let layout = Layout::for_value(&val);
        // SAFETY: the layout of a real T is nonzero
        let mem: *mut u8 = unsafe { alloc(layout) };
        assert!(!mem.is_null(), "arena allocation failed");
        // SAFETY: fresh valid allocation of T's layout — which is the
        // cell's layout too (UnsafeCell is repr(transparent))
        unsafe { std::ptr::write(mem as *mut PersistentCell<T>, PersistentCell::new(val)) };
        // SAFETY: mem holds a valid cell we just wrote; adopting it as
        // the box's allocation (the layouts match), then erasing the
        // CELL through the CellSave impl above
        let cell: Box<dyn CellSave> = unsafe { Box::from_raw(mem as *mut PersistentCell<T>) };
        let fat: *mut dyn CellSave = Box::into_raw(cell);
        // SAFETY: pointer-to-pointer components of a fat pointer
        let (data, vtable): (*mut (), *const ()) = unsafe { std::mem::transmute(fat) };
        let idx = ARENA.lock().unwrap().len();
        ARENA.lock().unwrap().push(Erased { data, vtable });
        ArenaSlot { idx }
    }

    fn fat(&self) -> *mut dyn CellSave {
        let e = ARENA.lock().unwrap()[self.idx];
        // SAFETY: reassemble the registered fat pointer
        unsafe { std::mem::transmute(e) }
    }
}

impl Deref for ArenaSlot {
    type Target = dyn CellSave;
    fn deref(&self) -> &Self::Target {
        DEREF_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: the registered entry is live for the program's life
        unsafe { &*self.fat() }
    }
}

impl DerefMut for ArenaSlot {
    fn deref_mut(&mut self) -> &mut Self::Target {
        DEREF_MUT_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: as Deref; the exclusivity is the slot's own
        // (the driver owns the only handle chain over this index)
        unsafe { &mut *self.fat() }
    }
}

// SAFETY: the registered fat pointer IS the stored line the Derefs
// spring from (its data component carries the allocation's
// provenance — no freshly minted reference); and entries are never
// removed, so the backing store outlives every handle.
unsafe impl AsPtr for ArenaSlot {
    type Target = dyn CellSave;

    unsafe fn as_ptr(this: *mut Self) -> *mut Self::Target {
        // SAFETY: `this` is a live slot under the minter's exclusivity;
        // the registry entry is live for the program's life (the
        // never-remove discipline), so the reassembled fat pointer IS
        // the store line itself — returned raw, no fresh reference.
        unsafe { (*this).fat() }
    }
}

struct Machine {
    children: Vec<PersistentCell<ArenaSlot>>,
    steps: i32,
}
struct Counter {
    val: i32,
}

/// the drive vocabulary ON THE HANDLE OVER THE CELL — the mint's
/// receiver for this tree is the cell (K is not a box)
impl Trait for InnerHandle<PersistentCell<Machine>> {
    fn step(&mut self) {
        self.steps += 1; // the historical TB failure site (auto-deref: handle -> cell -> machine)
        // the children WRITE too — every arena line takes the
        // write-save-write ride, not just the root's
        self.fanout(
            &|m: &PersistentCell<Machine>| m.children.iter().collect(),
            |mut o: OuterHandle<'_, ArenaSlot, dyn Trait>| o.step(),
        )
        .expect("the cycle breaker does not fire here");
        self.safepoint();
    }
    fn observe(&mut self) -> String {
        self.safepoint(); // the parking window
        let kids: Vec<String> = self
            .fanout(
                &|m: &PersistentCell<Machine>| m.children.iter().collect(),
                |mut o| o.observe(),
            )
            .expect("the cycle breaker does not fire here")
            .into_iter()
            .collect();
        format!("M({}, [{}])", self.steps, kids.join(","))
    }
}

impl Trait for InnerHandle<PersistentCell<Counter>> {
    fn step(&mut self) {
        self.val += 1;
    }
    fn observe(&mut self) -> String {
        format!("C({})", self.val)
    }
}

impl SaveAble for Machine {
    fn save(&self) -> String {
        let kids: Vec<String> = self.children.iter().map(|c| c.save()).collect();
        format!("M({}, [{}])", self.steps, kids.join(","))
    }
}
impl SaveAble for Counter {
    fn save(&self) -> String {
        format!("C({})", self.val)
    }
}

/// a save while parked in the safepoint windows
fn park_save(
    outer: &mut OuterHandle<'_, ArenaSlot, dyn Trait>,
    ck: &Checkpointer<ArenaSlot>,
) -> String {
    std::thread::scope(|s| {
        let t = s.spawn({
            let ck = ck.clone();
            move || {
                let guard = ck.request();
                guard.save()
            }
        });
        while !t.is_finished() {
            outer.observe();
        }
        t.join().unwrap()
    })
}

fn main() {
    let m = PersistentCell::new(ArenaSlot::new(Machine {
        children: vec![
            PersistentCell::new(ArenaSlot::new(Counter { val: 1 })),
            PersistentCell::new(ArenaSlot::new(Counter { val: 1 })),
        ],
        steps: 0,
    }));
    independent_task_root(&mut { m }, |mut outer, ck| {
        let mut snaps = Vec::new();
        for _ in 0..3 {
            snaps.push(park_save(&mut outer, &ck)); // the save
            outer.step(); // every node writes (root + children)
        }
        snaps.push(park_save(&mut outer, &ck));
        for s in &snaps {
            println!("snap: {}", s);
        }
        // progress: every round's snapshot is distinct (writes visible)
        let mut distinct = snaps.clone();
        distinct.sort();
        distinct.dedup();
        assert_eq!(distinct.len(), snaps.len(), "snapshots must show progress");
        // the container's DerefMut is NOT exercised anymore: the mint
        // projects through `AsPtr` raws only — a materialized `&mut`
        // on the mint path would go Unique on the first write and
        // freeze on the guard's read (the historical TB failure at the
        // write-save-write ride above). The counter doubles as a
        // canary: any DerefMut reintroduced on the mint path shows
        // here. The SHARED Deref stays: the reader's guard legitimately
        // derefs the container (schedule-dependent count).
        let dm = DEREF_MUT_CALLS.load(Ordering::Relaxed);
        let d = DEREF_CALLS.load(Ordering::Relaxed);
        assert_eq!(dm, 0, "DerefMut on the mint path (raws only — a mint &mut freezes under Tree Borrows)");
        println!("DerefMut calls: {}, Deref calls: {} (the mint is raw-only: DerefMut must stay 0)", dm, d);
        println!("final: {}", outer.observe());
    });
}
