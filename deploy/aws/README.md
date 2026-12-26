# xiaobrain on AWS

One small EC2 instance runs the container. The image is stored in ECR, settings
and secrets in SSM Parameter Store, and memory on its own encrypted disk.
Nothing is reachable from the internet: you open the admin page through an SSM
tunnel.

This template passes `cfn-lint`, and the repository's tests run its start-up
script with stand-in commands (`tests/test_xiaobrain_deploy.py`). It has been
deployed to one real AWS account with the script below, and updated there, and a
real speaker was answered from the server. A reboot and a replaced instance have
only been tried with stand-ins.

Expect roughly 7 to 10 USD a month: a `t4g.micro` instance, 12 GB of disk and
the public IPv4 address AWS bills for. `t4g.nano` is cheaper and has enough
memory for the container, with little to spare.

## The short way

One script does steps 1 to 3 below and can be run again to update. It asks
before it creates anything. The easiest place for it is
[AWS CloudShell](https://console.aws.amazon.com/cloudshell/), a terminal in the
browser that already has the AWS CLI and Docker. There, choose a region at the
top right (Ireland or London, see step 1), upload
`xiaobrain-data/mi.token` from your computer (Actions, Upload file), and run:

```shell
git clone -b claude/gracious-cannon-elja5p https://github.com/YitianChenJKZ/xiaoai.git && bash xiaoai/deploy/aws/deploy ~/mi.token
```

Delete the uploaded file afterwards (`rm ~/mi.token`): it is a login to your
Xiaomi account. To remove everything again, or the old server after a move to
another region (give the region it is in):

```shell
aws cloudformation delete-stack --region eu-west-1 --stack-name xiaobrain
aws ecr delete-repository --region eu-west-1 --repository-name xiaobrain --force
aws ssm delete-parameters --region eu-west-1 --names $(aws ssm get-parameters-by-path --region eu-west-1 --path /xiaobrain --query 'Parameters[].Name' --output text)
```

The last one removes the stored model key and Xiaomi login. The memory disk is
kept as a snapshot in EC2, to be deleted there.

Afterwards, `on-server` next to it runs xiaobrain's own commands on the server,
for example to add a document or to turn the speaker down between answers:

```shell
python3 xiaoai/deploy/aws/on-server doc add family-notes.md
```

```shell
python3 xiaoai/deploy/aws/on-server quiet 5
```

## Step by step

You need the AWS CLI, Docker, and the
[Session Manager plugin](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html)
on your computer, and a default VPC in the region (every new account has one).

## 1. Push the image

Run from the repository root. Take Ireland (`eu-west-1`) or London (`eu-west-2`):
there Xiaomi's services answer from nearby. From Asia the history and the
microphone are served from mainland China, and many AWS addresses cannot reach
it: a server in Singapore stopped hearing the speaker after a while, and Tokyo
could not connect at all.

```shell
REGION=eu-west-1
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

## 2. Store the settings and secrets

Each parameter directly under `/xiaobrain` becomes an environment variable of
the container, and is read again every time the service starts. `read -rs`
keeps a secret out of your shell history.

The model key:

```shell
read -rs VALUE && aws ssm put-parameter --region "$REGION" --type SecureString --overwrite --name /xiaobrain/ANTHROPIC_API_KEY --value "$VALUE"
```

The Xiaomi login, after `pdm run xiaobrain login` has saved it on your computer.
This stores the same line that `xiaobrain login --export` prints, taken from the
token file, because a terminal cuts a line this long short when it is pasted at
a prompt (after 1,024 characters on macOS):

```shell
aws ssm put-parameter --region "$REGION" --type SecureString --overwrite --name /xiaobrain/XIAOBRAIN_MI_TOKEN --value "$(base64 < xiaobrain-data/mi.token | tr -d '\n')"
```

A password of your choice for the admin page, at least 8 characters long:

```shell
read -rs VALUE && aws ssm put-parameter --region "$REGION" --type SecureString --overwrite --name /xiaobrain/XIAOBRAIN_ADMIN_TOKEN --value "$VALUE"
```

Your time zone, so the assistant knows what time it is where you are:

```shell
aws ssm put-parameter --region "$REGION" --type String --overwrite --name /xiaobrain/XIAOBRAIN_TIMEZONE --value Europe/London
```

Any other setting can be added the same way, for example
`/xiaobrain/XIAOBRAIN_PERSONA` or `/xiaobrain/XIAOBRAIN_MODEL`. A value may run
over several lines (a persona, or `XIAOBRAIN_NATIVE_PATTERNS` with one pattern
on each line). Parameters whose names are not settings of xiaobrain or of the
model SDKs (`XIAOBRAIN_…`, `ANTHROPIC_…`, `OPENAI_…`, `MI_USER`, `MI_PASS`,
`MI_DID`) are ignored.

## 3. Deploy

The template wants the id of an Amazon Linux 2023 arm64 image. Look up the
current one once; the stack then keeps using it, so later updates do not
replace the instance:

```shell
AMI=$(aws ssm get-parameter --region "$REGION" --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-arm64 --query Parameter.Value --output text)
```

```shell
aws cloudformation deploy --region "$REGION" --stack-name xiaobrain --template-file deploy/aws/template.yaml --capabilities CAPABILITY_IAM --parameter-overrides "ImageUri=$ACCOUNT.dkr.ecr.$REGION.amazonaws.com/xiaobrain:latest" "AmiId=$AMI"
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

After pushing a new image or changing a setting or secret, restart the service.
It fetches the image and every parameter again:

```shell
aws ssm send-command --region "$REGION" --instance-ids "$INSTANCE" --document-name AWS-RunShellScript --parameters '{"commands":["systemctl restart xiaobrain"]}'
```

The new settings are checked before the running container is replaced. If one
of them has a mistake in it, or the parameters or the image cannot be fetched,
the container that was running comes back with the settings it had, and the
start is tried again every minute until it works. The reason is in the log of
the start-up itself:

```shell
aws ssm start-session --region "$REGION" --target "$INSTANCE" --document-name AWS-StartInteractiveCommand --parameters '{"command":["sudo journalctl -u xiaobrain -n 50 --no-pager"]}'
```

If the Xiaomi login expires (the admin page status says so), run
`xiaobrain login` at home, store the new `XIAOBRAIN_MI_TOKEN` as in step 2, and
restart the service. A changed secret replaces the old token.

## Where the memory lives

Memory, documents, logs and the Xiaomi token are on a separate 4 GB disk
(`DataVolume` in the template), mounted at `/var/lib/xiaobrain`; the files are
in its `store` directory. It is not part of the instance, and CloudFormation
takes a snapshot of it if the stack is deleted or the disk is ever replaced.
Docker on the instance waits for that disk, and the container is given a
directory that exists only on it, so the service can never run on an empty
memory by accident.

When you run step 3 again later, leave `AmiId` out so the stack keeps the image
it has. Passing a different `AmiId` makes CloudFormation build a new instance;
the update then stops and rolls back rather than move the data disk, which is
the safe outcome. To move to a newer system image deliberately, take a snapshot
of the data disk first.
