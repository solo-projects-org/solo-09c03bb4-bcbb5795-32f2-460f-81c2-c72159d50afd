# GSB byte-level BPE corpus-gateway tokenizer — zero-dependency Node service.
# The engine and HTTP server use only the Node.js standard library.
FROM node:22-slim

WORKDIR /app

# Copy only the service (no npm dependencies are required).
COPY node_service/package.json ./package.json
COPY node_service/server.js ./server.js
COPY node_service/tokenizer.js ./tokenizer.js
COPY node_service/evaluator.js ./evaluator.js

ENV HOST=0.0.0.0 \
    PORT=8000 \
    NODE_ENV=production

EXPOSE 8000

# --expose-gc lets the server run a full collection after large batch
# responses so the resident set stays bounded under the 64 MiB increment
# budget.
HEALTHCHECK --interval=5s --timeout=5s --start-period=4s --retries=30 \
  CMD node -e "const http=require('http');const req=http.get({host:'127.0.0.1',port:Number(process.env.PORT||8000),path:'/health',timeout:3000},(r)=>{r.resume();process.exit(r.statusCode===200?0:1)});req.on('error',()=>process.exit(1));req.on('timeout',()=>{req.destroy();process.exit(1)})"

CMD ["node", "--expose-gc", "server.js"]
