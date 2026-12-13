import gateway from '../lib/gateway.js';
export default {fetch(request) { return gateway.fetch(request, process.env); }};
