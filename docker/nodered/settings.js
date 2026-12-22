// Node-RED settings for the CO326 digital twin (Phase 6).
// The Sparkplug B codec (Eclipse Tahu JavaScript, npm "sparkplug-payload") is shared with
// function nodes as global.get('sparkplug').
module.exports = {
    flowFile: 'flows.json',
    flowFilePretty: true,
    credentialSecret: false,          // the flow keeps no credentials; the InfluxDB token comes from env
    uiPort: process.env.PORT || 1880,
    functionGlobalContext: {
        sparkplug: require('sparkplug-payload').get('spBv1.0')
    },
    functionExternalModules: false,
    exportGlobalContextKeys: false,
    logging: { console: { level: 'info', metrics: false, audit: false } },
    editorTheme: { projects: { enabled: false }, tours: false },
    diagnostics: { enabled: false }
};
