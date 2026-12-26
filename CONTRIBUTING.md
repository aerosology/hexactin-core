# Contributing to Hexactine Core

Bug reports, ideas and code are welcome. Before a larger change, please open an issue first, so that no work is done in vain.

## License of your contribution

You keep the copyright in what you write, and you stay the author of your commits. There is no contributor license agreement. You license
your contribution under the license of the place it goes to:

- `interface/`: [MIT](interface/LICENSE)
- everything else: [GPL-3.0-or-later](LICENSE)

If you bring code or data from somewhere else, say in the pull request where it comes from and which license it has. It must be compatible
with the license above; new sources are named in [NOTICE.md](NOTICE.md).

## Sign your commits off

Every commit of a contribution ends with a line with your name and an e-mail address:

```
Signed-off-by: Jane Doe <jane@example.com>
```

`git commit -s` adds it. With this line you confirm the [Developer Certificate of Origin 1.1](https://developercertificate.org/): in short,
that you wrote the contribution or otherwise have the right to submit it under the license above. If your employer has rights in your
work, get their permission first. Name and address stay public for good; the noreply address of GitHub is fine.

Only a person can sign off, not a tool. Whoever used an AI tool answers for the result like for their own code.

## Code

[AGENTS.md](AGENTS.md) has the rules for the code, for people as well. One change is one commit. Run `npm run check` before you
open a pull request; no tests run on GitHub.
