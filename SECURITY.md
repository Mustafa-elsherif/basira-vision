# Security

Report a problem privately through **Security → Report a vulnerability** on this repository.

## Privacy

The page runs the model inside the browser. Drawings never leave the device: the page has no upload, no analytics and no third-party script. A content policy limits the page to files from its own site, so an injected script could not send data elsewhere.

## Safe loading

- Python weights use safetensors, which cannot run code when opened. `torch.load` is not used.
- The browser file is JSON. Every weight is checked against its declared shape before use, in Python and in JavaScript.
- The dataset archive is downloaded at a pinned commit and checked against SHA-256.
- Pages build text with `textContent` only, so letter names and results cannot become markup.

## Limits

GitHub Pages cannot send response headers, so the content policy is set in a `<meta>` tag. That form does not support `frame-ancestors`, so the page can be framed by other sites. It holds nothing worth stealing by framing.
