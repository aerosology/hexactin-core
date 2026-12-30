# How it runs in the browser

[Overview](../ARCHITECTURE.md)

A computation can take minutes. Meanwhile the page has to stay usable, and "Cancel" has to work at once. So the core does not run inside the
page but beside it, in background programs of the browser called *workers*.

```mermaid
flowchart LR
    page["Page"] <-->|messages| relay["Relay<br>always answers"]
    relay <--> engine["Engine<br>does one job at a time"]
    engine <--> pool["Threads<br>share the work"]
```

- The **relay** is the contact for the page. It does not compute, so it is always free to answer.
- The **engine** does the job. It works in short steps and reports its progress in between.
- The **threads** each take a share of the work. All of them use the same memory.

The Rust code runs here as *WebAssembly*, a format that browsers execute almost like a normal program.

## What happens when you cancel

The relay writes a short note into the memory that it shares with the engine. The engine looks there often, even in the middle of a long
computation, and stops. If it has not stopped after 0.9 seconds, the page ends the worker and starts a new one.

## What happens after a crash

The job is reported as failed, and a new core starts. Nothing from the memory of the old one is used again.

## How many threads compute

The core starts with two thirds of the processor's threads. More of them often make it no faster, because they all wait for the same memory.
During an optimization it tries other numbers and keeps the fastest. This is safe because the number of threads never changes the result.

Browsers allow shared memory only on pages with certain security settings. Without them the core computes with one thread. The
[description of the interface](../../interface/README.md) names these settings.

## Why the result is always the same

Computers round every number a little, so the order in which numbers are added changes the last digits. The core therefore always adds in the
same order, no matter which thread finishes first.

---

Details: [notes on browser, memory and threads](../notes/browser.md)
