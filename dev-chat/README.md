# Common-dev guest chat

A standalone website that lets anyone send prompts to a Common-dev model without
installing software, contributing hardware, or downloading weights. Run it on
one machine with access to the local Common-dev inference client.

## Start

1. Start or keep running a Common-dev peer with its chat API enabled. All model
   stages must be covered by peers, not necessarily by this machine.
2. From this directory, run:

   ```sh
   python3 server.py
   ```

3. Open http://127.0.0.1:8788. The site checks the actual Common-dev API
   at http://127.0.0.1:11441/health, and will show offline or incomplete coverage
   until the model can answer.
4. For a temporary public demo, use an installed Cloudflare Tunnel client:

   ```sh
   cloudflared tunnel --url http://127.0.0.1:8788
   ```

   Share the HTTPS URL printed by the tunnel. Keep the node, gateway and tunnel
   running. For a permanent hostname, configure a named tunnel in your account
   or use your existing HTTPS reverse proxy. Do not expose port 11441 directly.

The gateway defaults to one concurrent generation and six submissions per IP
per minute, with a 512 output-token cap and a 12,000-character conversation cap.
The local tunnel must overwrite CF-Connecting-IP; if using a different proxy,
adjust the trusted client IP handling before public exposure. This is a small
demo, not a production multi-tenant service. Add stronger abuse controls and
monitoring before broad promotion.

The gateway does not log chat prompts or store conversations. The browser keeps
conversation history in memory only. Model peers can see inference inputs;
users should not submit confidential information.

To check the implementation:

```sh
python3 -m unittest -v test_handlers
python3 -m unittest -v test_server
```

The second suite needs permission to bind temporary loopback sockets.
