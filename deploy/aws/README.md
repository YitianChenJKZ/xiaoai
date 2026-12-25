# xiaobrain on AWS

One small EC2 instance runs the container. The image is stored in ECR, the three
secrets in SSM Parameter Store, and memory on the instance's encrypted disk.
Nothing is reachable from the internet: you open the admin page through an SSM
tunnel.

This template passes `cfn-lint` but has not been deployed to a real AWS account
from this repository's test setup, so treat the first deployment as the test.

Expect roughly 7 to 10 USD a month: a `t4g.micro` instance, 8 GB of disk and the
public IPv4 address AWS bills for. `t4g.nano` is cheaper and has enough memory
for the container, with little to spare.

You need the AWS CLI, Docker, and the
[Session Manager plugin](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html)
on your computer, and a default VPC in the region (every new account has one).

## 1. Push the image

Run from the repository root. Pick any region; one in Asia is closest to
Xiaomi's servers (Hong Kong, `ap-east-1`, has to be enabled on the account first).

```shell
REGION=ap-southeast-1
```

```shell
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
```

```shell
aws ecr create-repository --region "$REGION" --repository-name xiaobrain
```

```shell
aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "$ACCOUNT.dkr.ecr.$REGION.amazonaws.com"
```

```shell
docker buildx build --platform linux/arm64 -f deploy/Dockerfile -t "$ACCOUNT.dkr.ecr.$REGION.amazonaws.com/xiaobrain:latest" --push .
```

## 2. Store the secrets

Each parameter under `/xiaobrain` becomes an environment variable of the
container. `read -rs` keeps the value out of your shell history.

The model key:

```shell
read -rs VALUE && aws ssm put-parameter --region "$REGION" --type SecureString --overwrite --name /xiaobrain/ANTHROPIC_API_KEY --value "$VALUE"
```

The Xiaomi login. Paste the output of `pdm run xiaobrain login --export`:

```shell
read -rs VALUE && aws ssm put-parameter --region "$REGION" --type SecureString --overwrite --name /xiaobrain/XIAOBRAIN_MI_TOKEN --value "$VALUE"
```

A password of your choice for the admin page:

```shell
read -rs VALUE && aws ssm put-parameter --region "$REGION" --type SecureString --overwrite --name /xiaobrain/XIAOBRAIN_ADMIN_TOKEN --value "$VALUE"
```

Any other setting can be added the same way, for example
`/xiaobrain/XIAOBRAIN_PERSONA` or `/xiaobrain/XIAOBRAIN_MODEL`.

## 3. Deploy

```shell
aws cloudformation deploy --region "$REGION" --stack-name xiaobrain --template-file deploy/aws/template.yaml --capabilities CAPABILITY_IAM --parameter-overrides "ImageUri=$ACCOUNT.dkr.ecr.$REGION.amazonaws.com/xiaobrain:latest"
```

```shell
INSTANCE=$(aws cloudformation describe-stacks --region "$REGION" --stack-name xiaobrain --query "Stacks[0].Outputs[?OutputKey=='InstanceId'].OutputValue" --output text)
```

The instance installs Docker and starts the container within a few minutes.
Then talk to the speaker.

## 4. Look after it

Open the admin page at http://localhost:8080/ (leave this running while you use it):

```shell
aws ssm start-session --region "$REGION" --target "$INSTANCE" --document-name AWS-StartPortForwardingSession --parameters '{"portNumber":["8080"],"localPortNumber":["8080"]}'
```

Read the log:

```shell
aws ssm start-session --region "$REGION" --target "$INSTANCE" --document-name AWS-StartInteractiveCommand --parameters '{"command":["sudo docker logs --tail 100 -f xiaobrain"]}'
```

After pushing a new image or changing a secret, restart the service; it fetches
both again:

```shell
aws ssm send-command --region "$REGION" --instance-ids "$INSTANCE" --document-name AWS-RunShellScript --parameters '{"commands":["systemctl restart xiaobrain"]}'
```

If the Xiaomi login expires (the admin page status says so), store a new
`XIAOBRAIN_MI_TOKEN`, then remove the old token file before restarting, because
the secret is only used when no token file exists:

```shell
aws ssm send-command --region "$REGION" --instance-ids "$INSTANCE" --document-name AWS-RunShellScript --parameters '{"commands":["rm -f /var/lib/xiaobrain/mi.token","systemctl restart xiaobrain"]}'
```

Memory lives on the instance disk (`/var/lib/xiaobrain`). Deleting the stack
deletes it; take an EBS snapshot first if you want to keep it.
