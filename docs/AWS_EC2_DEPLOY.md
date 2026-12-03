# AWS EC2 Production Deployment Guide (GitHub Actions -> ECR -> SSM + Caddy + EBS)

Zero local Docker required. GitHub Actions runs `pytest`, builds the 2-stage Docker image, pushes to **Amazon ECR**, and deploys via **AWS SSM** (no SSH port 22 needed) onto an **EC2** instance with persistent **EBS** storage (`/opt/jobsearchagent/state` holding `jobs.csv`, `profile.json`, and SQLite HITL `checkpoints.db`).

---

## 1. Create Amazon ECR Repository (Mumbai `ap-south-1`)
1. Open **AWS Console** -> switch region (top-right) to **Asia Pacific (Mumbai) `ap-south-1`**.
2. Search **ECR** -> **Create repository**:
   - Visibility: `Private`
   - Repository name: `jobsearchagent`
   - Click **Create**.

---

## 2. Create IAM Role for EC2 (SSM + ECR Read)
1. Open **IAM** -> **Roles** -> **Create role**.
2. Trusted entity: **AWS service** -> **EC2** -> **Next**.
3. Attach these 2 AWS managed policies:
   - `AmazonSSMManagedInstanceCore`
   - `AmazonEC2ContainerRegistryReadOnly`
4. Role name: `JobSearchAgentEC2Role` -> **Create role**.

---

## 3. Launch EC2 Instance (Covered by $100-$200 Credits)
1. Open **EC2** -> **Launch instance**:
   - **Name**: `jobsearchagent-prod`
   - **OS Image**: **Ubuntu Server 24.04 LTS** (`64-bit x86`)
   - **Instance type**: `t3.small` (2 GB RAM, ~$20/mo) or `t3.micro` (1 GB RAM, ~$12/mo)
   - **Key pair**: Proceed without key pair (we use AWS SSM Session Manager instead of SSH!)
   - **Network settings**:
     - Allow **HTTP (80)** from `Anywhere (0.0.0.0/0)`
     - Allow **HTTPS (443)** from `Anywhere (0.0.0.0/0)`
     - *(Do NOT open SSH Port 22!)*
   - **Configure storage**: `16 GiB gp3`
   - **Advanced details** -> **IAM instance profile**: select `JobSearchAgentEC2Role`
   - **Advanced details** -> **User data**: paste this bootstrap script so Docker, AWS CLI, and Caddy install automatically on first boot:

```bash
#!/bin/bash
set -e
apt-get update -y
apt-get install -y docker.io curl unzip caddy
systemctl enable --now docker

# Install AWS CLI v2 for ECR login
curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o /tmp/awscliv2.zip
unzip -q /tmp/awscliv2.zip -d /tmp
/tmp/aws/install
rm -rf /tmp/aws /tmp/awscliv2.zip

# Persistent app state directory on EBS (jobs.csv & profile.json)
mkdir -p /opt/jobsearchagent/state
touch /opt/jobsearchagent/.env

# Configure Caddy reverse proxy (:80 -> 127.0.0.1:8000)
cat << 'CADDY' > /etc/caddy/Caddyfile
:80 {
    reverse_proxy 127.0.0.1:8000
}
CADDY
systemctl restart caddy
```

2. Click **Launch instance** and copy your **Instance ID** (e.g., `i-0abc123...`) and **Public IPv4 address**.

*(Optional Auto-HTTPS with Caddy: Point a free `duckdns.org` or custom domain A-record to your EC2 Public IP and replace `:80` in `/etc/caddy/Caddyfile` with `your-domain.duckdns.org` -> `systemctl reload caddy`. Caddy automatically provisions Let's Encrypt TLS!)*

---

## 4. Add API Keys to EC2 via AWS SSM Session Manager (No SSH Needed)
1. In **EC2 Console**, select `jobsearchagent-prod` -> **Connect** -> **Session Manager** tab -> **Connect**.
2. Create `/opt/jobsearchagent/.env` with your production keys:
```bash
sudo tee /opt/jobsearchagent/.env > /dev/null << 'EOF'
GROQ_API_KEY=gsk_your_key
GROQ_AGENT_MODEL=openai/gpt-oss-120b
GROQ_JUDGE_MODEL=qwen/qwen3.8-27b
FIRECRAWL_API_KEY=fc-your_key
FIRECRAWL_MCP_TRANSPORT=streamable_http
LANGFUSE_PUBLIC_KEY=pk-lf-your_key
LANGFUSE_SECRET_KEY=sk-lf-your_key
LANGFUSE_BASE_URL=https://cloud.langfuse.com
LANGFUSE_TRACING_ENVIRONMENT=production
EOF
sudo chmod 600 /opt/jobsearchagent/.env
```

---

## 5. Create IAM User for GitHub Actions & Add GitHub Secrets
1. In **IAM** -> **Users** -> **Create user** (`github-actions-deployer`).
2. Attach inline/managed permissions for ECR push + SSM `SendCommand` / `GetCommandInvocation` on your account/instance (for quick start: `AmazonEC2ContainerRegistryPowerUser` + `AmazonSSMFullAccess`).
3. Create **Access key** -> **Third-party service** -> copy Access Key ID & Secret.
4. In your GitHub repo -> **Settings -> Secrets and variables -> Actions -> New repository secret**, add:
   - `AWS_ACCESS_KEY_ID`
   - `AWS_SECRET_ACCESS_KEY`
   - `AWS_REGION` = `ap-south-1`
   - `ECR_REPOSITORY` = `jobsearchagent`
   - `EC2_INSTANCE_ID` = `i-0abc123...`

Every push to `main` now runs **`pytest` + React build -> ECR Docker Push -> EC2 SSM Rolling Deploy -> `/api/health` Check** automatically!
