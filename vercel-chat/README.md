# Common-dev hosted chat

Deploy this directory to Vercel. Set production `GUEST_GATEWAY_URL` to the HTTPS origin of the restricted `dev-chat/server.py` gateway, not a layer peer tunnel or raw inference API. The browser requires no install. Keep the gateway and a fully covered Common-dev model online. The proxy returns offline status if no gateway is configured.
