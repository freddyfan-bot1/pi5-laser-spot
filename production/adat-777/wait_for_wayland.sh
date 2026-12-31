#!/bin/sh
# Wait for the labwc Wayland socket of uid 1000 to exist (lightdm autologin creates it).
SOCK=/run/user/1000/wayland-0
i=0
while [ $i -lt 180 ]; do
  if [ -S "$SOCK" ]; then exit 0; fi
  i=$((i+1))
  sleep 1
done
echo "wait_for_wayland: $SOCK still missing after 180s" >&2
exit 1
