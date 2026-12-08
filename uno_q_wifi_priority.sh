#!/usr/bin/env bash
# ==============================================================================
# Arduino UNO Q Wi-Fi Hotspot Priority & Public Wi-Fi Isolation Guard
# Ensures Arduino UNO Q ALWAYS prioritizes the target Phone Hotspot (e.g. "realme C25")
# and NEVER stays stuck on Campus / Venue Public Wi-Fi during demos or finals.
#
# Usage:
#   bash uno_q_wifi_priority.sh                     # uses default hotspot ("realme C25")
#   bash uno_q_wifi_priority.sh "MyHotspot" "pass"  # custom hotspot SSID & password
# ==============================================================================
set -e

HOTSPOT_SSID="${1:-${IPOMOEA_HOTSPOT_SSID:-realme C25}}"
HOTSPOT_PASS="${2:-${IPOMOEA_HOTSPOT_PASS:-asdfghjkl}}"
GUARD_CONF="/etc/default/ipomoea-wifi"
GUARD_SCRIPT="/usr/local/bin/uno-q-wifi-guard.sh"
GUARD_SERVICE="/etc/systemd/system/uno-q-wifi-guard.service"
NM_CONF="/etc/NetworkManager/conf.d/99-ipomoea-hotspot.conf"

echo "================================================================"
echo " Configuring Arduino UNO Q Wi-Fi Hotspot Lock"
echo " Target Hotspot SSID : ${HOTSPOT_SSID}"
echo "================================================================"

if ! command -v nmcli >/dev/null 2>&1; then
  echo "[WARN] NetworkManager (nmcli) not found on this host. Skipping nmcli setup."
  exit 0
fi

# 1. Disable Wi-Fi powersave and scan MAC randomization so mobile hotspots never drop UNO Q
sudo mkdir -p /etc/NetworkManager/conf.d
sudo bash -c "cat > ${NM_CONF}" <<'EOF'
[connection]
wifi.powersave = 2

[device]
wifi.scan-rand-mac-address = no
EOF

# 2. Save runtime hotspot credentials for the background systemd guard
sudo bash -c "cat > ${GUARD_CONF}" <<EOF
HOTSPOT_SSID="${HOTSPOT_SSID}"
HOTSPOT_PASS="${HOTSPOT_PASS}"
EOF

# 3. Demote ALL saved public/campus Wi-Fi profiles so they NEVER auto-connect uninvited
echo "[1/3] Disabling auto-connect on other saved/public Wi-Fi profiles..."
while IFS=: read -r conn_uuid conn_name conn_type; do
  if [ "$conn_type" = "802-11-wireless" ] || [ "$conn_type" = "wifi" ]; then
    profile_ssid="$(nmcli -g 802-11-wireless.ssid connection show "$conn_uuid" 2>/dev/null || echo "")"
    if [ "$profile_ssid" != "$HOTSPOT_SSID" ] && [ "$conn_name" != "$HOTSPOT_SSID" ]; then
      echo "   - Demoting profile '${conn_name}' (SSID: ${profile_ssid:-unknown}) -> autoconnect=no, priority=-100"
      sudo nmcli connection modify "$conn_uuid" connection.autoconnect no connection.autoconnect-priority -100 2>/dev/null || true
    fi
  fi
done < <(nmcli -t -f UUID,NAME,TYPE connection show 2>/dev/null || true)

# 4. Create or pin the Target Hotspot profile with maximum priority (999)
echo "[2/3] Locking priority (999) for hotspot '${HOTSPOT_SSID}'..."
WIFI_DEV="$(nmcli -t -f DEVICE,TYPE device status 2>/dev/null | awk -F: '$2=="wifi"{print $1; exit}')"

if [ -n "$WIFI_DEV" ]; then
  EXISTING_UUID="$(nmcli -t -f UUID,NAME,TYPE connection show 2>/dev/null | awk -F: -v target="$HOTSPOT_SSID" '($3=="802-11-wireless" || $3=="wifi") && $2==target {print $1; exit}')"
  if [ -n "$EXISTING_UUID" ]; then
    sudo nmcli connection modify "$EXISTING_UUID" \
      802-11-wireless.ssid "$HOTSPOT_SSID" \
      802-11-wireless-security.key-mgmt wpa-psk \
      802-11-wireless-security.psk "$HOTSPOT_PASS" \
      802-11-wireless.powersave 2 \
      connection.autoconnect yes \
      connection.autoconnect-priority 999 \
      connection.autoconnect-retries 0 2>/dev/null || true
  else
    sudo nmcli connection add \
      type wifi \
      ifname "$WIFI_DEV" \
      con-name "$HOTSPOT_SSID" \
      ssid "$HOTSPOT_SSID" \
      wifi-sec.key-mgmt wpa-psk \
      wifi-sec.psk "$HOTSPOT_PASS" \
      802-11-wireless.powersave 2 \
      connection.autoconnect yes \
      connection.autoconnect-priority 999 \
      connection.autoconnect-retries 0 2>/dev/null || true
  fi
fi

# 5. Install persistent background watchdog service (uno-q-wifi-guard.service)
echo "[3/3] Installing background Wi-Fi priority guard service (uno-q-wifi-guard.service)..."
sudo bash -c "cat > ${GUARD_SCRIPT}" <<'EOF'
#!/usr/bin/env bash
# Background watchdog: immediately switches Arduino UNO Q off any public/campus Wi-Fi
# onto the target mobile hotspot whenever the hotspot is in range.

CONFIG_FILE="/etc/default/ipomoea-wifi"
if [ -f "$CONFIG_FILE" ]; then
  # shellcheck disable=SC1090
  source "$CONFIG_FILE"
fi

HOTSPOT_SSID="${HOTSPOT_SSID:-realme C25}"
HOTSPOT_PASS="${HOTSPOT_PASS:-asdfghjkl}"

while true; do
  WIFI_DEV="$(nmcli -t -f DEVICE,TYPE device status 2>/dev/null | awk -F: '$2=="wifi"{print $1; exit}')"
  if [ -n "$WIFI_DEV" ]; then
    # Enforce autoconnect=no on any newly created non-hotspot Wi-Fi profiles
    while IFS=: read -r conn_uuid conn_name conn_type; do
      if [ "$conn_type" = "802-11-wireless" ] || [ "$conn_type" = "wifi" ]; then
        profile_ssid="$(nmcli -g 802-11-wireless.ssid connection show "$conn_uuid" 2>/dev/null || echo "")"
        if [ "$profile_ssid" != "$HOTSPOT_SSID" ] && [ "$conn_name" != "$HOTSPOT_SSID" ]; then
          cur_ac="$(nmcli -g connection.autoconnect connection show "$conn_uuid" 2>/dev/null || echo "")"
          if [ "$cur_ac" != "no" ]; then
            nmcli connection modify "$conn_uuid" connection.autoconnect no connection.autoconnect-priority -100 2>/dev/null || true
          fi
        fi
      fi
    done < <(nmcli -t -f UUID,NAME,TYPE connection show 2>/dev/null || true)

    ACTIVE_SSID="$(nmcli -t -f ACTIVE,SSID dev wifi 2>/dev/null | awk -F: '$1=="yes" || $1=="*" {print $2; exit}')"
    if [ "$ACTIVE_SSID" != "$HOTSPOT_SSID" ]; then
      # Check if target mobile hotspot is visible in airwaves
      FOUND_SSID="$(nmcli -t -f SSID dev wifi list --rescan auto 2>/dev/null | grep -Fx "$HOTSPOT_SSID" | head -n 1 || true)"
      if [ -n "$FOUND_SSID" ]; then
        echo "[WIFI_GUARD] Hotspot '${HOTSPOT_SSID}' detected (current: '${ACTIVE_SSID:-none}'). Switching now..."
        nmcli connection up "$HOTSPOT_SSID" 2>/dev/null || nmcli dev wifi connect "$HOTSPOT_SSID" password "$HOTSPOT_PASS" ifname "$WIFI_DEV" 2>/dev/null || true
      fi
    fi
  fi
  sleep 8
done
EOF

sudo chmod +x "${GUARD_SCRIPT}"

sudo bash -c "cat > ${GUARD_SERVICE}" <<EOF
[Unit]
Description=Arduino UNO Q Target Hotspot Priority & Anti-Public-WiFi Guard
After=NetworkManager.service
Wants=NetworkManager.service

[Service]
Type=simple
ExecStart=${GUARD_SCRIPT}
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl reload NetworkManager 2>/dev/null || true
sudo systemctl daemon-reload
sudo systemctl enable uno-q-wifi-guard.service
sudo systemctl restart uno-q-wifi-guard.service || true

echo "[+] Wi-Fi Hotspot Guard Active!"
echo "    Active Wi-Fi: $(nmcli -t -f ACTIVE,SSID dev wifi 2>/dev/null | awk -F: '$1=="yes" || $1=="*" {print $2; exit}')"
