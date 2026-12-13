#!/usr/bin/env bash
# One-time provisioning. Resume only by the exact new DM UUID before first write.
set -euo pipefail
export PATH=/usr/sbin:/usr/bin:/sbin:/bin LC_ALL=C
umask 077
[[ $EUID == 0 && $(hostname -s) == topton ]]
exec 9>/run/lock/moex-data-volume.lock
flock -n 9
[[ $(findmnt -no SOURCE /) == /dev/mapper/ubuntu--vg-ubuntu--lv ]]
vgs --units g -o vg_name,vg_size,vg_free ubuntu-vg
lvs -a ubuntu-vg
[[ $(pvs --noheadings -o vg_name /dev/nvme0n1p3 | xargs) == ubuntu-vg ]]
free=$(vgs --noheadings --units m --nosuffix -o vg_free ubuntu-vg | xargs)
[[ "$free" =~ ^[0-9]+([.][0-9]+)?$ ]]
[[ ! -e /data && ! -L /data ]]
[[ -f /etc/fstab && ! -L /etc/fstab ]]
awk '$2=="/data"{exit 1}' /etc/fstab
findmnt --verify --tab-file /etc/fstab
id marcel >/dev/null
dev=/dev/ubuntu-vg/data
if [[ $# == 0 ]]; then
    awk -v m="$free" 'BEGIN{exit !(m>=800*1024)}'
    [[ ! -e $dev && ! -L $dev ]]
    vgcfgbackup ubuntu-vg
    lvcreate --zero n --wipesignatures n -L 700G -n data ubuntu-vg
else
    [[ $# == 1 && $1 =~ ^LVM-[[:alnum:]]{64}$ ]]
    sys=/sys/class/block/$(basename "$(readlink -f "$dev")")
    [[ $(cat "$sys/dm/uuid") == "$1" ]]
    awk '$5!=0 || $7!=0 {exit 1}' "$sys/stat"
    [[ -z $(lsblk -no MOUNTPOINTS "$dev" | xargs) ]]
fi
udevadm settle
[[ -b $dev && $(blockdev --getsize64 "$dev") == 751619276800 ]]
signatures=$(wipefs --noheadings --output TYPE "$dev")
[[ -z $signatures ]] || { echo "Unexpected signature. Stopping."; exit 1; }
mkfs.ext4 -m 1 -L moex-data "$dev"
uuid=$(blkid -s UUID -o value "$dev")
[[ "$uuid" =~ ^[a-f0-9-]{36}$ ]]
mkdir -m 0755 /data
mount -t ext4 -o nodev,nosuid "$dev" /data
[[ $(findmnt -no UUID /data) == "$uuid" ]]
install -d -m 0750 -o marcel -g "$(id -gn marcel)" /data/moex
backup=$(mktemp /etc/fstab.before-moex.XXXXXX)
cp -p /etc/fstab "$backup"
tmp=$(mktemp /etc/fstab.moex.XXXXXX)
cp -p /etc/fstab "$tmp"
printf '\nUUID=%s /data ext4 defaults,nodev,nosuid,nofail 0 2\n' "$uuid" >> "$tmp"
findmnt --verify --tab-file "$tmp"
cmp /etc/fstab "$backup"
mv -T "$tmp" /etc/fstab
systemctl daemon-reload
vgs --units g -o vg_name,vg_size,vg_free ubuntu-vg
df -h / /data
echo "Verified /data, fstab backup $backup"
