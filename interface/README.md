# Interface between a page and a compute core

This page describes how a web page uses Hexactine Core. The core runs in a web worker and communicates with the page exclusively by messages; the
two share neither memory nor functions. A page can therefore use any core that understands these messages, and the core can be used by any page.
This folder is under the MIT license.

| File | Content |
|---|---|
| [protocol.ts](protocol.ts) | Types of all messages and jobs, and the version number `INTERFACE` |
| [cases.ts](cases.ts) | Types for load cases, natural frequencies and buckling, used by `protocol.ts` |
| [client.ts](client.ts) | `EngineClient`, a ready-to-use implementation of the page's side. A page can use its own instead. |

## Getting started

The module of the core is a folder with static files. The page loads `worker.js` from its own origin:

```ts
