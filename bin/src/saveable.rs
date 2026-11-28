//! The SaveAble shape: the client's own subtrait vocabulary on the
//! slot, read through the checkpoint guard.
//!
//! `K = Box<dyn SaveAble>` directly: the one-hop bounds
//! (`K::Target: HandleAble<V>`) are satisfied by the `HandleAble`
//! supertrait carrying `box_innerhandle` into the vtable — the mint
//! dispatches through it, the guard reads through the cell and the
//! box. Zero client unsafe (the wrapper the old Target-equality
//! bound forced is gone with that bound).

use hslib::{ Checkpointer,OuterHandle, PersistentCell, HandleAble, InnerHandle, independent_task_root};

/// the drive vocabulary (as in the main demo)
trait Trait: Send {
    fn bark(&mut self) -> i32;
}

/// the CLIENT's save vocabulary: a subtrait of HandleAble
trait SaveAble: HandleAble<dyn Trait> {
    fn save(&self) -> String;
}

/// the slot: a box of erased SaveAble NODES
type SaveSlot = Box<dyn SaveAble>;

struct MyStruct {
    children: Vec<PersistentCell<SaveSlot>>,
}
struct YourStruct {
    val: i32,
}

impl Trait for InnerHandle<MyStruct> {
    fn bark(&mut self) -> i32 {
        let sums: Vec<i32> = self.fanout(
            &|m: &MyStruct| m.children.iter().collect(),
            |mut o| o.bark(),
        )
        .expect("the cycle breaker does not fire here");
        self.safepoint();
        sums.iter().sum()
    }
}

impl Trait for InnerHandle<YourStruct> {
    fn bark(&mut self) -> i32 {
        self.val
    }
}

impl SaveAble for MyStruct {
    fn save(&self) -> String {
        let kids: Vec<String> = self.children.iter().map(|c| { (**c).save() }).collect();
        format!("My({})", kids.join(","))
    }
}
impl SaveAble for YourStruct {
    fn save(&self) -> String {
        format!("{}", self.val)
    }
}

fn main() {
    let mut m = PersistentCell::new(Box::new(MyStruct {
        children: vec![
            PersistentCell::new(Box::new(YourStruct { val: 5 }) as SaveSlot),
            PersistentCell::new(Box::new(YourStruct { val: 7 }) as SaveSlot),
        ],
    }) as SaveSlot);
    independent_task_root(&mut m, |mut outer: OuterHandle<SaveSlot, dyn Trait>, checkpointer: Checkpointer<SaveSlot>| {
        // THE SNAPSHOT READS CLIENT VOCABULARY through the guard's &K
        let ck = checkpointer.clone();
        std::thread::scope(|scope| {
            let checker = scope.spawn(move || {
                let guard = ck.request();
                let snapshot: String = { (**guard).save() };
                println!("checkpoint snapshot: {}", snapshot);
            });
            let first = outer.bark();
            println!("sum: {}", first);
            // the install, K directly:
            let successor: SaveSlot = Box::new(YourStruct { val: 42 });
            outer.replace(successor).expect("the cycle breaker does not fire here");
            let second = outer.bark();
            println!("sum: {}", second);
            checker.join().expect("checker");
        });
    });
}
