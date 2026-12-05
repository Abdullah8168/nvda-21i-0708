#!/bin/bash
# EC2 user-data for Ubuntu 24.04: swap, Docker Engine + Compose plugin, repository checkout.
# The private .env is copied separately over SSH (never stored in user-data or Git).
set -euxo pipefail
exec > /var/log/nvda-bootstrap.log 2>&1

if [ ! -f /swapfile ]; then
  fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

apt-get update -y
apt-get install -y ca-certificates curl git
curl -fsSL https://get.docker.com | sh
usermod -aG docker ubuntu
systemctl enable --now docker

if [ ! -d /opt/nvda/.git ]; then
  git clone https://github.com/Abdullah8168/nvda-21i-0708.git /opt/nvda
fi
chown -R ubuntu:ubuntu /opt/nvda
touch /var/log/nvda-bootstrap.done
