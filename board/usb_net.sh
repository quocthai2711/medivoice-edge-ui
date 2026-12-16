#!/bin/bash
# Turn the board's USB-C port into a USB network card (CDC-NCM) and hand the laptop an IP via
# NetworkManager "shared" mode (DHCP). Board = 10.42.0.1. Not persistent across reboot.
set -eu
UDC="${1:-a600000.usb}"
G=/sys/kernel/config/usb_gadget/medivoice
modprobe libcomposite
mountpoint -q /sys/kernel/config || mount -t configfs none /sys/kernel/config
if [ -d "$G" ]; then
  echo "" > "$G/UDC" 2>/dev/null || true
else
  mkdir -p "$G"
  cd "$G"
  echo 0x1d6b > idVendor          # Linux Foundation
  echo 0x0104 > idProduct         # Multifunction Composite Gadget
  echo 0x0100 > bcdDevice
  echo 0x0200 > bcdUSB
  echo 0xEF > bDeviceClass        # Misc / IAD so Windows binds UsbNcm
  echo 0x02 > bDeviceSubClass
  echo 0x01 > bDeviceProtocol
  mkdir -p strings/0x409
  echo "MV$(cat /etc/machine-id | cut -c1-8)" > strings/0x409/serialnumber
  echo "MediVoice" > strings/0x409/manufacturer
  echo "MediVoice RB3 USB network" > strings/0x409/product
  mkdir -p configs/c.1/strings/0x409
  echo "NCM" > configs/c.1/strings/0x409/configuration
  echo 250 > configs/c.1/MaxPower
  mkdir -p functions/ncm.usb0
  ln -s functions/ncm.usb0 configs/c.1/
fi
cd "$G"
echo "$UDC" > UDC
sleep 2
IFACE="$(cat functions/ncm.usb0/ifname)"
echo "gadget bound to $UDC, interface $IFACE, udc state: $(cat /sys/class/udc/$UDC/state)"
nmcli con delete medivoice-usb >/dev/null 2>&1 || true
nmcli con add type ethernet ifname "$IFACE" con-name medivoice-usb \
  ipv4.method shared ipv4.addresses 10.42.0.1/24 ipv6.method disabled autoconnect yes >/dev/null
nmcli con up medivoice-usb >/dev/null && echo "medivoice-usb up"
ip -4 -br addr show "$IFACE"
