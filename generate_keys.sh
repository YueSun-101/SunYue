#!/bin/bash

# 生成密钥脚本 - macOS
# 支持生成 SSH 密钥、随机密码、API 令牌、TLS 私钥

set -e

KEYS_DIR="${HOME}/.generated_keys"
mkdir -p "$KEYS_DIR"

echo "=== 密钥生成工具 ==="
echo ""
echo "1) SSH 密钥 (Ed25519 - 推荐)"
echo "2) SSH 密钥 (RSA 4096)"
echo "3) 随机密码 (32位)"
echo "4) API 令牌 / 随机字符串"
echo "5) TLS 私钥 + 自签名证书"
echo "6) 退出"
echo ""
read -p "请选择 [1-6]: " choice

case $choice in
  1)
    read -p "输入密钥文件名 (默认: id_ed25519): " keyname
    keyname=${keyname:-id_ed25519}
    read -p "输入注释/邮箱 (默认: user@mac): " comment
    comment=${comment:-user@mac}
    ssh-keygen -t ed25519 -C "$comment" -f "$KEYS_DIR/$keyname" -N ""
    echo ""
    echo "SSH 公钥:"
    cat "$KEYS_DIR/${keyname}.pub"
    echo ""
    echo "私钥保存位置: $KEYS_DIR/$keyname"
    ;;

  2)
    read -p "输入密钥文件名 (默认: id_rsa): " keyname
    keyname=${keyname:-id_rsa}
    read -p "输入注释/邮箱 (默认: user@mac): " comment
    comment=${comment:-user@mac}
    ssh-keygen -t rsa -b 4096 -C "$comment" -f "$KEYS_DIR/$keyname" -N ""
    echo ""
    echo "SSH 公钥:"
    cat "$KEYS_DIR/${keyname}.pub"
    echo ""
    echo "私钥保存位置: $KEYS_DIR/$keyname"
    ;;

  3)
    read -p "输入密码长度 (默认: 32): " length
    length=${length:-32}
    password=$(openssl rand -base64 "$length" | cut -c1-${length})
    echo ""
    echo "生成的密码: $password"
    echo "$password" > "$KEYS_DIR/password_$(date +%Y%m%d_%H%M%S).txt"
    echo "已保存到: $KEYS_DIR/"
    ;;

  4)
    read -p "输入令牌长度 (默认: 64): " length
    length=${length:-64}
    token=$(openssl rand -hex "$((length/2))")
    echo ""
    echo "生成的令牌: $token"
    echo "$token" > "$KEYS_DIR/token_$(date +%Y%m%d_%H%M%S).txt"
    echo "已保存到: $KEYS_DIR/"
    ;;

  5)
    read -p "输入证书文件名前缀 (默认: server): " prefix
    prefix=${prefix:-server}
    read -p "输入域名/CN (默认: localhost): " domain
    domain=${domain:-localhost}
    openssl req -x509 -nodes -days 365 -newkey rsa:2048 \
      -keyout "$KEYS_DIR/${prefix}.key" \
      -out "$KEYS_DIR/${prefix}.crt" \
      -subj "/CN=$domain" \
      -addext "subjectAltName=DNS:$domain,DNS:*.$domain"
    echo ""
    echo "私钥: $KEYS_DIR/${prefix}.key"
    echo "证书: $KEYS_DIR/${prefix}.crt"
    ;;

  6)
    echo "退出"
    exit 0
    ;;

  *)
    echo "无效选择"
    exit 1
    ;;
esac

echo ""
echo "完成。所有文件保存在: $KEYS_DIR"
