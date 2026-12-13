# penning_trap_sim

Interactive simulation of a charged particle in a Penning trap, built with
[egui](https://github.com/emilk/egui) and eframe. UC Berkeley Physics 105 FA2026 extra-credit enrichment
project by Leigh Zaman.

URL: [https://leigh-johnson.github.io/penning_trap_sim/](https://leigh-johnson.github.io/penning_trap_sim/)

## Development

Native:

```sh
cargo run --release
```

Web (one-time setup: `rustup target add wasm32-unknown-unknown` and
`cargo install --locked trunk`):

```sh
trunk serve --release
```

Then open http://127.0.0.1:8080.

## Guide

`guide.html` holds the instruction manual and the discussion of the physics.
Trunk copies it next to the app, and the app page links to it from the left
end of the top bar. Its equations are typeset by KaTeX, loaded from a CDN.

## Deploy

Every push to `main` runs `.github/workflows/deploy.yml`, which builds the web
app with Trunk and publishes it to GitHub Pages. One-time setup: in the
repository's Settings > Pages, set the source to "GitHub Actions".

## License

MIT. See `LICENSE`.
