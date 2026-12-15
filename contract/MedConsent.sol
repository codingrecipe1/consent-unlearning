// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract MedConsent {
    struct Shard {
        bytes32 root;
        uint32 version;
        uint32 pending;
        uint64 oldestPending;
    }
    struct Withdrawal {
        bytes32 commit;
        uint32 shardId;
        uint32 shardVersion;
        uint64 time;
        bool resolved;
    }
    struct Model {
        bool registered;
        uint64 time;
        uint32[] versions;
    }

    address public hospital;
    uint64 public deadline;
    uint32 public shardCount;
    mapping(uint256 => Shard) public shards;
    mapping(uint256 => Withdrawal) public withdrawals;
    uint256 public withdrawalCount;
    mapping(bytes32 => bool) public withdrawn;
    mapping(bytes32 => Model) private models;

    event ShardCommitted(uint256 indexed shardId, bytes32 root, uint32 version);
    event ConsentWithdrawn(uint256 indexed reqId, uint256 indexed shardId, bytes32 commit);
    event UnlearningRecorded(uint256 indexed shardId, bytes32 oldRoot, bytes32 newRoot, uint32 version, uint256 resolved);
    event ModelRegistered(bytes32 indexed modelHash);

    modifier onlyHospital() { require(msg.sender == hospital, "not hospital"); _; }

    constructor(uint32 s, uint64 deadlineSec) {
        hospital = msg.sender;
        shardCount = s;
        deadline = deadlineSec;
    }

    function commitShard(uint256 shardId, bytes32 root) public onlyHospital {
        require(shardId < shardCount, "bad shard");
        require(shards[shardId].root == bytes32(0), "already committed");
        shards[shardId].root = root;
        shards[shardId].version = 1;
        emit ShardCommitted(shardId, root, 1);
    }

    function _verify(bytes32 leaf, bytes32[] memory proof, bytes32 root) internal pure returns (bool) {
        bytes32 h = leaf;
        for (uint256 i = 0; i < proof.length; i++) {
            bytes32 p = proof[i];
            h = h < p ? sha256(abi.encodePacked(h, p)) : sha256(abi.encodePacked(p, h));
        }
        return h == root;
    }

    function withdrawConsent(uint256 shardId, bytes32 commit, bytes32[] memory proof) public returns (uint256 reqId) {
        Shard storage s = shards[shardId];
        require(s.root != bytes32(0), "no shard");
        require(!withdrawn[commit], "already withdrawn");
        require(_verify(commit, proof, s.root), "not in shard");
        withdrawn[commit] = true;
        reqId = ++withdrawalCount;
        withdrawals[reqId] = Withdrawal(commit, uint32(shardId), s.version, uint64(block.timestamp), false);
        if (s.pending == 0) s.oldestPending = uint64(block.timestamp);
        s.pending += 1;
        emit ConsentWithdrawn(reqId, shardId, commit);
    }

    function recordUnlearning(uint256 shardId, bytes32 newRoot, uint256[] memory reqIds) public onlyHospital {
        Shard storage s = shards[shardId];
        require(s.pending > 0 && reqIds.length == s.pending, "must resolve all pending");
        require(newRoot != s.root, "root unchanged");
        for (uint256 i = 0; i < reqIds.length; i++) {
            Withdrawal storage w = withdrawals[reqIds[i]];
            require(w.shardId == shardId && !w.resolved && w.time != 0, "bad request");
            w.resolved = true;
        }
        bytes32 old = s.root;
        s.root = newRoot;
        s.version += 1;
        s.pending = 0;
        s.oldestPending = 0;
        emit UnlearningRecorded(shardId, old, newRoot, s.version, reqIds.length);
    }

    function registerModel(bytes32 modelHash) public onlyHospital {
        require(!models[modelHash].registered, "exists");
        Model storage m = models[modelHash];
        m.registered = true;
        m.time = uint64(block.timestamp);
        for (uint256 i = 0; i < shardCount; i++) m.versions.push(shards[i].version);
        emit ModelRegistered(modelHash);
    }

    function isModelValid(bytes32 modelHash) public view returns (bool) {
        Model storage m = models[modelHash];
        if (!m.registered) return false;
        for (uint256 i = 0; i < shardCount; i++) {
            Shard storage s = shards[i];
            if (m.versions[i] < s.version) return false;
            if (s.pending > 0 && block.timestamp > s.oldestPending + deadline) return false;
        }
        return true;
    }

    function modelVersions(bytes32 modelHash) public view returns (uint32[] memory) {
        return models[modelHash].versions;
    }
}

contract PerPatientConsent {
    mapping(bytes32 => uint8) public state;
    function registerConsent(bytes32 commit) public { state[commit] = 1; }
    function withdrawConsent(bytes32 commit) public { require(state[commit] == 1, "no consent"); state[commit] = 2; }
}
