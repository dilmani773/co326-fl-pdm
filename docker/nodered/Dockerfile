# Node-RED with the dashboard and the Sparkplug B codec built in.
FROM nodered/node-red:4.0
RUN npm install --no-audit --no-fund --omit=dev @flowfuse/node-red-dashboard@1.41.0 sparkplug-payload@1.0.3
# settings.js lives in /data (bind mount); this lets it require the packages above
ENV NODE_PATH=/usr/src/node-red/node_modules
