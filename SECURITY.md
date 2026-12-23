# Security

Report a problem privately through **Security → Report a vulnerability** on this repository.

## Privacy

The page runs the model inside the browser. Drawings never leave the device: the page has no upload, no analytics and no third-party script. The page limits network requests and executable scripts to its own origin. The hosting service receives standard requests for the site and model files.

## Safe loading

- Python weights use safetensors, which cannot run code when opened. `torch.load` is not used.
- The browser file is JSON. Every weight is checked against its declared shape before use, in Python and in JavaScript.
- The dataset archive is downloaded at a pinned commit and checked against SHA-256.
- Pages build text with `textContent` only, so letter names and results cannot become markup.

## Limits

GitHub Pages cannot send response headers, so the content policy is set in a `<meta>` tag. That form does not support `frame-ancestors`, so the page can be framed by other sites. Open the published URL directly before drawing. Never upload sensitive documents to third-party tools.

## Local input

The CLI checks dimensions before decoding pixels and limits images to 20 million pixels. Use isolated, small letter crops. The CLI prints the supplied file name. Keep paths out of shared logs if they contain personal information. The page uses a drawing pad and does not ask for camera, file or account access.
