# Common-dev guest chat

Run `common-dev join --guest` (with your usual model/layer flags and chat API enabled). The node opens a restricted HTTPS tunnel and writes a private guest link to the path printed by join. Share the complete URL, including its # fragment; anyone with the link can use the node while it is online. Stopping/restarting the node revokes the old link. Keys are not stored by Vercel or sent in URL paths. Requests go directly from the browser to the guest tunnel. The raw inference API stays on loopback. No hosting or installation is required for visitors.

For an optional operator-managed gateway, set `GUEST_GATEWAY_URL` in Vercel. Guest links do not use this setting.
