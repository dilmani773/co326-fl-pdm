"""
Builds docker/nodered/flows.json (Phase 6 digital twin, Level 3: engines with RUL, learned levels).
Run from the repo root:  python tools/make_nodered_flows.py
You can also edit the flow in the Node-RED editor; then this file is only the starting point.
"""
import json
from pathlib import Path

TAB = "co326_twin_tab"
nodes = []


def add(n):
    nodes.append(n)
    return n["id"]


# ---------------- function bodies ----------------
DECODE = r"""// Sparkplug B decode (host application side).
// Keeps alias -> name maps from NBIRTH/DBIRTH. Unknown alias -> NCMD rebirth (max once per 5 s).
const sp = global.get('sparkplug');
const parts = msg.topic.split('/');            // spBv1.0 / group / type / edge / [device]
const group = parts[1], type = parts[2], edge = parts[3], device = parts[4] || null;
if (['NCMD', 'DCMD', 'STATE'].includes(type)) return null;

let p;
try { p = sp.decodePayload(msg.payload); }
catch (e) { node.warn('Sparkplug decode failed on ' + msg.topic); return null; }
const num = v => (v !== null && v !== undefined && typeof v.toNumber === 'function') ? v.toNumber() : v;

const key = edge + '/' + (device || '');
const aliases = flow.get('aliases') || {};
if (type === 'NBIRTH' || type === 'DBIRTH') {
    const map = {};
    for (const m of p.metrics) if (m.name && m.alias !== undefined && m.alias !== null) map[num(m.alias)] = m.name;
    aliases[key] = map;
    flow.set('aliases', aliases);
}
const map = aliases[key] || {};
const metrics = {};
let unknown = false;
for (const m of p.metrics) {
    const name = m.name || map[num(m.alias)];
    if (!name) { unknown = true; continue; }
    metrics[name] = num(m.value);
}

let rebirth = null;
if (unknown) {
    const last = context.get('lastRebirth') || 0;
    if (Date.now() - last > 5000) {
        context.set('lastRebirth', Date.now());
        node.warn('Unknown alias from ' + key + ', sending NCMD rebirth');
        rebirth = {
            topic: `spBv1.0/${group}/NCMD/${edge}`,
            payload: sp.encodePayload({ timestamp: Date.now(),
                metrics: [{ name: 'Node Control/Rebirth', type: 'Boolean', value: true }] })
        };
    }
    if (type === 'DDATA') return [null, rebirth];   // cannot use it without names
}
// measurement time = the metric timestamp (the window time); payload timestamp = when it was sent
const mts = p.metrics.length && p.metrics[0].timestamp ? num(p.metrics[0].timestamp) : null;
const historical = p.metrics.some(m => m.isHistorical);
msg.payload = { group, type, edge, device, ts: mts || num(p.timestamp) || Date.now(), seq: num(p.seq),
                historical, metrics };
return [msg, rebirth];
"""

TWIN = r"""// Digital twin state: one record per machine, kept in flow context 'twin'.
// Outputs: 1 InfluxDB lines, 2 machine table, 3 MMAS chart points, 4 events, 5 machine list, 6 RUL chart points
// Two kinds of device: bearings (MMAS from the autoencoder) and engines (RUL, Level 3).
const STATUS = { 0: 'NORMAL', 1: 'WARNING', 2: 'ABNORMAL', 3: 'MAINTENANCE' };
const twin = flow.get('twin') || {};
const events = flow.get('events') || [];
const d = msg.payload, M = d.metrics, out = [null, null, null, null, null, null];
const time = t => new Date(t).toLocaleTimeString('en-GB');
function event(machine, text) {
    events.unshift({ Time: time(Date.now()), Machine: machine || d.edge, Event: text });
    events.length = Math.min(events.length, 30);
    out[3] = { payload: events };
    out[0] = out[0] || [];
    out[0].push({ payload: `event,gateway=${esc(d.edge)},machine=${esc(machine || 'gateway')} text="${text.replace(/"/g, "'")}" ${Date.now()}` });
}
function esc(s) { return String(s).replace(/[ ,=]/g, '\\$&'); }

if (d.type === 'NBIRTH') {
    event(null, `gateway ${d.edge} online (bdSeq ${M.bdSeq}, ${M['Node Info/Version'] || ''})`);
} else if (d.type === 'NDEATH') {
    for (const k of Object.keys(twin)) if (twin[k].gateway === d.edge && twin[k].online) twin[k].online = false;
    event(null, `gateway ${d.edge} OFFLINE (bdSeq ${M.bdSeq})`);
} else if (d.device) {
    const r = twin[d.device] || (twin[d.device] = { machine: d.device, gateway: d.edge, status: null });
    if (d.type === 'DBIRTH') {
        r.online = true;
        r.model = M['Properties/Model'] || '';
        r.warning = M['Properties/WarningThr'];
        r.abnormal = M['Properties/AbnormalThr'];
        r.maintenance = !!M['Device Control/Maintenance'];
        r.kind = M['Properties/Kind'] || 'bearing';
        r.globalWarning = r.warning;
        event(d.device, `online (${r.kind}), model ${r.model || 'none'}`);
    } else if (d.type === 'DDEATH') {
        r.online = false;
        event(d.device, 'offline');
    } else if (d.type === 'DDATA') {
        r.online = true;
        r.last = d.ts;
        r.score = M['Health/Score'];
        r.mmas = M['Health/MMAS'];
        r.rms = M['Vibration/RMS'];
        r.condition = M['Machine/Condition'] || (M['Engine/Condition'] !== undefined ? 'cond ' + M['Engine/Condition'] : r.condition);
        r.rul = M['Health/RUL'];
        r.trueRul = M['Sim/TrueRUL'];
        r.cycle = M['Engine/Cycle'];
        if (M['Health/WarningLevel'] !== undefined && M['Health/WarningLevel'] !== null) {
            const own = Math.abs(M['Health/WarningLevel'] - r.globalWarning) > 1e-9;
            if (own && !r.ownLevel) event(d.device, `uses its own learned warning level ${M['Health/WarningLevel'].toFixed(3)}`);
            r.ownLevel = own;
            r.warning = M['Health/WarningLevel'];
        }
        if (M['Health/Learning'] && !r.learning) event(d.device, 'learning its healthy level');
        r.learning = !!M['Health/Learning'];
        r.maintenance = !!M['Device Control/Maintenance'];
        const st = M['Health/Status'];
        if (d.historical) r.backfilled = (r.backfilled || 0) + 1;
        if (st !== undefined && st !== null && st !== r.status && !d.historical) {
            if (r.status !== null && r.status !== undefined) event(d.device, `status ${STATUS[r.status]} -> ${STATUS[st]}`);
            r.status = st;
        }
        // InfluxDB line: numeric metrics as fields, condition as tag
        const fields = [];
        for (const [k, v] of Object.entries(M)) {
            if (v === null || v === undefined || typeof v === 'string') continue;
            const f = k.toLowerCase().replace(/[^a-z0-9]+/g, '_');
            fields.push(typeof v === 'boolean' ? `${f}=${v}` :
                        (k === 'Health/Status' || k.startsWith('Window/') || k.startsWith('Engine/')) ? `${f}=${Math.round(v)}i` : `${f}=${v}`);
        }
        if (fields.length) {
            out[0] = out[0] || [];
            out[0].push({ payload: `machine,gateway=${esc(d.edge)},machine=${esc(d.device)},condition=${esc(r.condition || 'unknown')} ${fields.join(',')} ${d.ts}` });
        }
        // chart: MMAS divided by the warning level, so 1.0 = warning and 1.5 = abnormal for every model
        // (live data only; historical data from a buffer goes to InfluxDB with its own time)
        if (r.mmas !== undefined && r.mmas !== null && r.warning && !d.historical) {
            const ratio = Math.min(r.mmas / r.warning, 5);
            // level lines first, so they always get the first two chart colours (orange, red)
            out[2] = [{ topic: 'warning level', payload: 1.0 }, { topic: 'abnormal level', payload: 1.5 },
                      { topic: d.device, payload: Math.round(ratio * 1000) / 1000 }];
        }
        // RUL chart (engines): predicted and true RUL, with the alarm levels from DBIRTH
        if (r.rul !== undefined && r.rul !== null && !d.historical) {
            out[5] = [{ topic: `warning (${r.warning})`, payload: r.warning },
                      { topic: `abnormal (${r.abnormal})`, payload: r.abnormal },
                      { topic: d.device + ' predicted', payload: Math.round(r.rul * 10) / 10 }];
            if (r.trueRul !== undefined && r.trueRul !== null) out[5].push({ topic: d.device + ' true', payload: r.trueRul });
        }
    }
    flow.set('twin', twin);
}
flow.set('events', events);

out[1] = { payload: Object.values(twin).sort((a, b) => a.machine.localeCompare(b.machine)).map(r => ({
    Machine: r.machine,
    Kind: r.kind || '-',
    Online: r.online ? 'yes' : 'NO',
    Status: r.maintenance ? 'MAINTENANCE' : (STATUS[r.status] || '-') + (r.learning ? ' (learning)' : ''),
    MMAS: r.mmas !== undefined && r.mmas !== null ? r.mmas.toFixed(3) : '-',
    'Warning level': r.kind === 'engine' ? `RUL <= ${r.warning}` :
                     r.warning ? r.warning.toFixed(3) + (r.ownLevel ? ' (own)' : '') : '-',
    'RUL (cycles)': r.rul !== undefined && r.rul !== null ? r.rul.toFixed(0) + (r.trueRul !== undefined && r.trueRul !== null ? ` (true ${r.trueRul})` : '') : '-',
    'RMS (g)': r.rms !== undefined && r.rms !== null ? r.rms.toFixed(4) : '-',
    Condition: r.condition || '-',
    Model: r.model || '-',
    'Last data': r.last ? time(r.last) : '-',
    'Backfilled': r.backfilled || 0
})) };
const names = Object.keys(twin).sort();
if (JSON.stringify(names) !== JSON.stringify(context.get('names'))) {
    context.set('names', names);
    out[4] = { options: names.map(n => ({ label: n, value: n })) };
}
return out;
"""

INFLUX = r"""// InfluxDB 2 write API (line protocol). URL and token come from the container environment.
msg.url = (env.get('INFLUX_URL') || 'http://influxdb:8086') + '/api/v2/write?org=co326&bucket=pdm&precision=ms';
msg.method = 'POST';
msg.headers = { 'Authorization': 'Token ' + env.get('INFLUX_TOKEN'), 'Content-Type': 'text/plain; charset=utf-8' };
return msg;
"""

INFLUX_CHECK = r"""// 204 = written. Anything else: show it once every 30 s, not on every message.
if (msg.statusCode === 204) { node.status({ fill: 'green', shape: 'dot', text: 'writing' }); return null; }
node.status({ fill: 'red', shape: 'ring', text: 'InfluxDB ' + msg.statusCode });
const last = context.get('last') || 0;
if (Date.now() - last > 30000) { context.set('last', Date.now()); node.warn('InfluxDB write failed: ' + msg.statusCode + ' ' + msg.payload); }
return null;
"""

SELECT = r"""// A click on a row of the machine table selects that machine for the command buttons.
const m = msg.payload && msg.payload.Machine;
if (!m) return null;
flow.set('selected', m);
node.status({ text: 'selected ' + m });
return { payload: m };
"""

DCMD = r"""// Operator command -> Sparkplug DCMD to the gateway that owns the machine.
const sp = global.get('sparkplug');
const machine = msg.machine || flow.get('selected');
const twin = flow.get('twin') || {};
if (!machine || !twin[machine]) { node.warn('Click a machine row in the table first'); node.status({ fill: 'red', text: 'no machine selected' }); return [null, null]; }
const cmds = {
    reset:     { name: 'Device Control/Reset MMAS', value: true,  text: 'reset MMAS' },
    rebirth:   { name: 'Device Control/Rebirth',    value: true,  text: 'rebirth' },
    maint_on:  { name: 'Device Control/Maintenance', value: true,  text: 'maintenance ON' },
    maint_off: { name: 'Device Control/Maintenance', value: false, text: 'maintenance OFF' },
    learn:     { name: 'Device Control/Learn Baseline', value: true, text: 'learn baseline' },
    clear:     { name: 'Device Control/Clear Baseline', value: true, text: 'clear baseline' }
};
const c = cmds[msg.payload];
if (!c) { node.warn('Unknown command ' + msg.payload); return [null, null]; }
const gw = twin[machine].gateway;
node.status({ fill: 'blue', text: `${c.text} -> ${machine}` });
const out = { topic: `spBv1.0/co326/DCMD/${gw}/${machine}`,
              payload: sp.encodePayload({ timestamp: Date.now(), metrics: [{ name: c.name, type: 'Boolean', value: c.value }] }) };
const events = flow.get('events') || [];
events.unshift({ Time: new Date().toLocaleTimeString('en-GB'), Machine: machine, Event: 'command sent: ' + c.text });
events.length = Math.min(events.length, 30);
flow.set('events', events);
return [out, { payload: events }];
"""

# ---------------- config nodes ----------------
TLS = add({"id": "co326_tls", "type": "tls-config", "name": "plant CA + nodered certificate",
           "cert": "/certs/nodered.crt", "key": "/certs/nodered.key", "ca": "/certs/ca.crt",
           "certname": "", "keyname": "", "caname": "", "servername": "", "verifyservercert": True,
           "alpnprotocol": ""})
BROKER = add({"id": "co326_broker", "type": "mqtt-broker", "name": "plant broker (TLS)", "broker": "${MQTT_HOST}",
              "port": "${MQTT_PORT}", "tls": TLS, "clientid": "node-red-twin", "autoConnect": True, "usetls": True,
              "protocolVersion": "4", "keepalive": "60", "cleansession": True, "autoUnsubscribe": True,
              "birthTopic": "", "birthQos": "0", "birthRetain": "false", "birthPayload": "", "birthMsg": {},
              "closeTopic": "", "closeQos": "0", "closeRetain": "false", "closePayload": "", "closeMsg": {},
              "willTopic": "", "willQos": "0", "willRetain": "false", "willPayload": "", "willMsg": {},
              "userProps": "", "sessionExpiry": ""})
UI = add({"id": "co326_ui", "type": "ui-base", "name": "CO326 twin", "path": "/dashboard", "appIcon": "",
          "includeClientData": True, "acceptsClientConfig": ["ui-notification", "ui-control"],
          "showPathInSidebar": False, "headerContent": "page", "navigationStyle": "default",
          "titleBarStyle": "default", "showReconnectNotification": True, "notificationDisplayTime": 1,
          "showDisconnectNotification": True, "allowInstall": False, "allowDebugView": True})
THEME = add({"id": "co326_theme", "type": "ui-theme", "name": "CO326 theme",
             "colors": {"surface": "#3d4a5c", "primary": "#3d4a5c", "bgPage": "#f4f5f7",
                        "groupBg": "#ffffff", "groupOutline": "#d9d9e0"},
             "sizes": {"density": "default", "pagePadding": "12px", "groupGap": "12px",
                       "groupBorderRadius": "4px", "widgetGap": "12px"}})
PAGE = add({"id": "co326_page", "type": "ui-page", "name": "Plant", "ui": UI, "path": "/plant", "icon": "factory",
            "layout": "grid", "theme": THEME,
            "breakpoints": [{"name": "Default", "px": 0, "cols": 3}, {"name": "Tablet", "px": 576, "cols": 6},
                            {"name": "Small Desktop", "px": 768, "cols": 9}, {"name": "Desktop", "px": 1024, "cols": 12}],
            "order": 1, "className": "", "visible": "true", "disabled": "false"})


def group(gid, name, width, order):
    return add({"id": gid, "type": "ui-group", "name": name, "page": PAGE, "width": width, "height": 1,
                "order": order, "showTitle": True, "className": "", "visible": "true", "disabled": "false",
                "groupType": "default"})


G_MACH = group("co326_g_machines", "Machines (digital twin). Click a row to select it for commands.", 12, 1)
G_TREND = group("co326_g_trend", "Health trend: MMAS divided by warning level", 8, 2)
G_CMD = group("co326_g_cmd", "Commands (Sparkplug DCMD)", 4, 3)
G_RUL = group("co326_g_rul", "Engines: remaining useful life (cycles)", 8, 4)
G_EVT = group("co326_g_events", "Events", 12, 5)

# ---------------- flow ----------------
add({"id": TAB, "type": "tab", "label": "CO326 twin", "disabled": False,
     "info": "Phase 6 digital twin. Sparkplug B in, InfluxDB out, dashboard at /dashboard, DCMD commands out."})


def fn(nid, name, func, outputs, x, y, wires):
    return add({"id": nid, "type": "function", "z": TAB, "name": name, "func": func, "outputs": outputs,
                "timeout": 0, "noerr": 0, "initialize": "", "finalize": "", "libs": [], "x": x, "y": y,
                "wires": wires})


def table(nid, name, grp, order, x, y, maxrows, select="none", wires=None):
    return add({"id": nid, "type": "ui-table", "z": TAB, "group": grp, "name": name, "label": "", "order": order,
                "width": 0, "height": 0, "maxrows": maxrows, "passthru": False, "autocols": True,
                "showSearch": False, "deselect": False, "selectionType": select, "columns": [],
                "mobileBreakpoint": "sm", "mobileBreakpointType": "defaults", "action": "replace",
                "uniqueKey": "", "className": "", "x": x, "y": y, "wires": wires or [[]]})


def button(nid, label, payload, order, x, y, color=""):
    return add({"id": nid, "type": "ui-button", "z": TAB, "group": G_CMD, "name": label, "label": label,
                "order": order, "width": 0, "height": 0, "emulateClick": False, "tooltip": "", "color": "",
                "bgcolor": color, "className": "", "icon": "", "iconPosition": "left", "payload": payload,
                "payloadType": "str", "topic": "cmd", "topicType": "str", "buttonColor": "", "textColor": "",
                "iconColor": "", "enableClick": True, "enablePointerdown": False, "pointerdownPayload": "",
                "pointerdownPayloadType": "str", "enablePointerup": False, "pointerupPayload": "",
                "pointerupPayloadType": "str", "x": x, "y": y, "wires": [["co326_fn_dcmd"]]})


add({"id": "co326_comment", "type": "comment", "z": TAB, "name": "Sparkplug B in -> twin state -> InfluxDB + dashboard. Dashboard buttons -> DCMD.",
     "info": "", "x": 330, "y": 40, "wires": []})
add({"id": "co326_mqtt_in", "type": "mqtt in", "z": TAB, "name": "spBv1.0/co326/#", "topic": "spBv1.0/co326/#",
     "qos": "1", "datatype": "buffer", "broker": BROKER, "nl": False, "rap": True, "rh": 0, "inputs": 0,
     "x": 140, "y": 120, "wires": [["co326_fn_decode"]]})
fn("co326_fn_decode", "Sparkplug decode", DECODE, 2, 360, 120, [["co326_fn_twin"], ["co326_mqtt_out"]])
fn("co326_fn_twin", "Twin state", TWIN, 6, 580, 160,
   [["co326_fn_influx"], ["co326_tbl_machines"], ["co326_chart"], ["co326_tbl_events"], [], ["co326_chart_rul"]])
fn("co326_fn_influx", "InfluxDB write", INFLUX, 1, 820, 80, [["co326_http"]])
add({"id": "co326_http", "type": "http request", "z": TAB, "name": "POST /api/v2/write", "method": "use",
     "ret": "txt", "paytoqs": "ignore", "url": "", "tls": "", "persist": True, "proxy": "",
     "insecureHTTPParser": False, "authType": "", "senderr": False, "headers": [], "x": 1030, "y": 80,
     "wires": [["co326_fn_check"]]})
fn("co326_fn_check", "check write", INFLUX_CHECK, 1, 1230, 80, [[]])
table("co326_tbl_machines", "machine table (click a row)", G_MACH, 1, 840, 140, 0, "click", [["co326_fn_select"]])
add({"id": "co326_chart", "type": "ui-chart", "z": TAB, "group": G_TREND, "name": "MMAS / warning",
     "label": "MMAS / warning level (1.0 = warning, 1.5 = abnormal, capped at 5)", "order": 1,
     "chartType": "line", "category": "topic", "categoryType": "msg", "xAxisLabel": "", "xAxisProperty": "",
     "xAxisPropertyType": "timestamp", "xAxisType": "time", "xAxisFormat": "", "xAxisFormatType": "auto",
     "xmin": "", "xmax": "", "yAxisLabel": "", "yAxisProperty": "payload", "yAxisPropertyType": "msg",
     "ymin": "0", "ymax": "5", "bins": 10, "action": "append", "stackSeries": False, "pointShape": "false",
     "pointRadius": 2, "showLegend": True, "removeOlder": "10", "removeOlderUnit": "60",
     "removeOlderPoints": "", "colors": ["#e6a23c", "#c0392b", "#1f77b4", "#6a3d9a", "#2ca02c", "#8c564b",
                                         "#17becf", "#7f7f7f", "#bcbd22"],
     "textColor": ["#666666"], "textColorDefault": True, "gridColor": ["#e5e5e5"], "gridColorDefault": True,
     "width": 8, "height": 6, "className": "", "interpolation": "linear", "x": 830, "y": 180, "wires": [[]]})
add({"id": "co326_chart_rul", "type": "ui-chart", "z": TAB, "group": G_RUL, "name": "RUL",
     "label": "Predicted and true RUL (cycles); alarm when the prediction goes below a level", "order": 1,
     "chartType": "line", "category": "topic", "categoryType": "msg", "xAxisLabel": "", "xAxisProperty": "",
     "xAxisPropertyType": "timestamp", "xAxisType": "time", "xAxisFormat": "", "xAxisFormatType": "auto",
     "xmin": "", "xmax": "", "yAxisLabel": "", "yAxisProperty": "payload", "yAxisPropertyType": "msg",
     "ymin": "0", "ymax": "150", "bins": 10, "action": "append", "stackSeries": False, "pointShape": "false",
     "pointRadius": 1, "showLegend": True, "removeOlder": "10", "removeOlderUnit": "60",
     "removeOlderPoints": "", "colors": ["#e6a23c", "#c0392b", "#1f77b4", "#7f7f7f", "#6a3d9a", "#bcbd22",
                                         "#2ca02c", "#8c564b", "#17becf"],
     "textColor": ["#666666"], "textColorDefault": True, "gridColor": ["#e5e5e5"], "gridColorDefault": True,
     "width": 8, "height": 6, "className": "", "interpolation": "linear", "x": 830, "y": 260, "wires": [[]]})
table("co326_tbl_events", "events", G_EVT, 1, 820, 220, 0)
fn("co326_fn_select", "remember machine", SELECT, 1, 1080, 140, [["co326_txt_selected"]])
add({"id": "co326_txt_selected", "type": "ui-text", "z": TAB, "group": G_CMD, "order": 1, "width": 0, "height": 0,
     "name": "selected machine", "label": "Selected machine:", "format": "{{msg.payload}}", "layout": "row-left",
     "style": False, "font": "", "fontSize": 16, "color": "#717171", "wrapText": False, "className": "",
     "value": "payload", "valueType": "msg", "x": 1290, "y": 140, "wires": []})
button("co326_btn_reset", "Reset MMAS", "reset", 2, 140, 340)
button("co326_btn_rebirth", "Rebirth device", "rebirth", 3, 140, 380)
button("co326_btn_mon", "Maintenance ON", "maint_on", 4, 140, 420)
button("co326_btn_moff", "Maintenance OFF", "maint_off", 5, 140, 460)
button("co326_btn_learn", "Learn baseline", "learn", 6, 140, 500)
button("co326_btn_clear", "Clear baseline", "clear", 7, 140, 540)
fn("co326_fn_dcmd", "build DCMD", DCMD, 2, 380, 400, [["co326_mqtt_out"], ["co326_tbl_events"]])
add({"id": "co326_mqtt_out", "type": "mqtt out", "z": TAB, "name": "NCMD / DCMD", "topic": "", "qos": "1",
     "retain": "false", "respTopic": "", "contentType": "", "userProps": "", "correl": "", "expiry": "",
     "broker": BROKER, "x": 620, "y": 400, "wires": []})

out = Path("docker/nodered/flows.json")
out.write_text(json.dumps(nodes, indent=1))
print(f"wrote {out} ({len(nodes)} nodes)")
