// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import {Ownable} from "@openzeppelin/contracts/access/Ownable.sol";

/// @title ConsentLedger
/// @notice Purpose-bound, time-limited, revocable consent records for personal data.
///         Personal data never touches the chain: only the consent terms, the IPFS CID of
///         the encrypted payload, and a hash of the AI assessment the user saw.
/// @dev Vocabulary follows India's DPDP Act, 2023:
///      Data Principal = the user, Data Fiduciary = the organisation.
contract ConsentLedger is Ownable {
    // ---------------------------------------------------------------- types

    /// Expired is reached automatically when block time passes `expiresAt`;
    /// it is only *stored* once someone calls recordExpiry (for the audit trail).
    enum Status {
        Requested,
        Granted,
        Rejected,
        Revoked,
        Expired
    }

    enum Action {
        Requested,
        Granted,
        Rejected,
        Revoked,
        Accessed,
        Expired
    }

    struct Consent {
        uint256 id;
        address principal; // the user whose data is requested
        address fiduciary; // the organisation asking for it
        string purposeCategory; // e.g. "loan_application"
        string purpose; // plain-language purpose shown to the user
        string[] requestedFields; // what the organisation asked for
        string[] approvedFields; // what the user actually agreed to share
        uint64 requestedDuration; // seconds the organisation asked for
        uint64 requestedAt;
        uint64 grantedAt;
        uint64 expiresAt;
        uint64 closedAt; // when rejected, revoked or recorded as expired
        Status status;
        string dataCid; // IPFS CID of the encrypted payload
        bytes32 aiReportHash; // keccak256 of the AI report shown before consent
        uint8 aiRiskScore; // 0-100 over-collection risk shown before consent
        uint32 accessCount; // number of releases made by the gateway
    }

    // ------------------------------------------------------------ constants

    uint64 public constant MIN_DURATION = 1 minutes;
    uint64 public constant MAX_DURATION = 365 days;
    uint256 public constant MAX_FIELDS = 32;

    // -------------------------------------------------------------- storage

    address public gateway; // the only address allowed to log data releases

    uint256 public consentCount;
    mapping(uint256 => Consent) private consents;
    mapping(address => uint256[]) private idsByPrincipal;
    mapping(address => uint256[]) private idsByFiduciary;

    mapping(address => string) public organisationName;

    /// Hash chain over every state change. Each AuditEntry links to the previous
    /// one, so an auditor can replay the events and confirm nothing is missing.
    bytes32 public auditHead;
    uint256 public auditCount;

    // --------------------------------------------------------------- events

    event OrganisationRegistered(address indexed fiduciary, string name);
    event GatewayChanged(address indexed previousGateway, address indexed newGateway);

    event ConsentRequested(
        uint256 indexed id,
        address indexed principal,
        address indexed fiduciary,
        string purposeCategory,
        string purpose,
        string[] requestedFields,
        uint64 requestedDuration
    );
    event ConsentGranted(
        uint256 indexed id,
        address indexed principal,
        address indexed fiduciary,
        string[] approvedFields,
        uint64 expiresAt,
        string dataCid,
        bytes32 aiReportHash,
        uint8 aiRiskScore
    );
    event ConsentRejected(uint256 indexed id, address indexed principal, address indexed fiduciary);
    event ConsentRevoked(uint256 indexed id, address indexed principal, address indexed fiduciary);
    event ConsentExpired(uint256 indexed id, address indexed principal, address indexed fiduciary);
    event DataAccessed(uint256 indexed id, address indexed fiduciary, uint32 accessCount);

    event AuditEntry(
        uint256 indexed seq,
        uint256 indexed consentId,
        Action action,
        address indexed actor,
        uint64 timestamp,
        bytes32 prevHash,
        bytes32 entryHash
    );

    // ------------------------------------------------------------ modifiers

    modifier exists(uint256 id) {
        require(id > 0 && id <= consentCount, "Unknown consent");
        _;
    }

    modifier onlyPrincipal(uint256 id) {
        require(msg.sender == consents[id].principal, "Only the data principal");
        _;
    }

    constructor(address gateway_) Ownable(msg.sender) {
        gateway = gateway_;
        emit GatewayChanged(address(0), gateway_);
    }

    // ---------------------------------------------------------------- admin

    function setGateway(address gateway_) external onlyOwner {
        emit GatewayChanged(gateway, gateway_);
        gateway = gateway_;
    }

    // --------------------------------------------------------- organisation

    /// @notice An organisation must identify itself before it can ask for data.
    function registerOrganisation(string calldata name) external {
        require(bytes(name).length > 0, "Name required");
        organisationName[msg.sender] = name;
        emit OrganisationRegistered(msg.sender, name);
    }

    /// @notice Ask a user for specific data, for a stated purpose, for a stated period.
    function requestConsent(
        address principal,
        string calldata purposeCategory,
        string calldata purpose,
        string[] calldata fields,
        uint64 duration
    ) external returns (uint256 id) {
        require(bytes(organisationName[msg.sender]).length > 0, "Register organisation first");
        require(principal != address(0) && principal != msg.sender, "Invalid principal");
        require(bytes(purpose).length > 0, "Purpose required");
        require(fields.length > 0 && fields.length <= MAX_FIELDS, "1 to 32 data fields");
        require(duration >= MIN_DURATION && duration <= MAX_DURATION, "Duration out of range");
        for (uint256 i = 0; i < fields.length; i++) {
            require(bytes(fields[i]).length > 0, "Empty field name");
        }

        id = ++consentCount;
        Consent storage c = consents[id];
        c.id = id;
        c.principal = principal;
        c.fiduciary = msg.sender;
        c.purposeCategory = purposeCategory;
        c.purpose = purpose;
        c.requestedFields = fields;
        c.requestedDuration = duration;
        c.requestedAt = uint64(block.timestamp);
        c.status = Status.Requested;

        idsByPrincipal[principal].push(id);
        idsByFiduciary[msg.sender].push(id);

        emit ConsentRequested(id, principal, msg.sender, purposeCategory, purpose, fields, duration);
        _audit(id, Action.Requested);
    }

    // ------------------------------------------------------- data principal

    /// @notice Grant a request, optionally for fewer fields and a shorter period
    ///         than the organisation asked for.
    /// @param approvedFields subset of the requested fields
    /// @param approvedDuration seconds of access, at most the requested duration
    /// @param dataCid IPFS CID of the encrypted payload holding the approved fields
    /// @param aiReportHash keccak256 of the AI report the user was shown
    /// @param aiRiskScore 0-100 risk score from that report
    function grantConsent(
        uint256 id,
        string[] calldata approvedFields,
        uint64 approvedDuration,
        string calldata dataCid,
        bytes32 aiReportHash,
        uint8 aiRiskScore
    ) external exists(id) onlyPrincipal(id) {
        Consent storage c = consents[id];
        require(c.status == Status.Requested, "Not awaiting a decision");
        require(approvedFields.length > 0, "Approve at least one field");
        require(
            approvedDuration >= MIN_DURATION && approvedDuration <= c.requestedDuration,
            "Duration exceeds request"
        );
        require(bytes(dataCid).length > 0, "Data CID required");
        require(aiRiskScore <= 100, "Risk score is 0-100");
        require(_isSubset(approvedFields, c.requestedFields), "Field was not requested");

        c.approvedFields = approvedFields;
        c.grantedAt = uint64(block.timestamp);
        c.expiresAt = uint64(block.timestamp) + approvedDuration;
        c.dataCid = dataCid;
        c.aiReportHash = aiReportHash;
        c.aiRiskScore = aiRiskScore;
        c.status = Status.Granted;

        emit ConsentGranted(
            id,
            c.principal,
            c.fiduciary,
            approvedFields,
            c.expiresAt,
            dataCid,
            aiReportHash,
            aiRiskScore
        );
        _audit(id, Action.Granted);
    }

    function rejectConsent(uint256 id) external exists(id) onlyPrincipal(id) {
        Consent storage c = consents[id];
        require(c.status == Status.Requested, "Not awaiting a decision");
        c.status = Status.Rejected;
        c.closedAt = uint64(block.timestamp);
        emit ConsentRejected(id, c.principal, c.fiduciary);
        _audit(id, Action.Rejected);
    }

    /// @notice Withdraw consent. Takes effect in the same block.
    function revokeConsent(uint256 id) external exists(id) onlyPrincipal(id) {
        Consent storage c = consents[id];
        require(c.status == Status.Granted, "Consent is not active");
        require(block.timestamp < c.expiresAt, "Consent already expired");
        c.status = Status.Revoked;
        c.closedAt = uint64(block.timestamp);
        emit ConsentRevoked(id, c.principal, c.fiduciary);
        _audit(id, Action.Revoked);
    }

    // ---------------------------------------------------- expiry and access

    /// @notice Write an expiry into the audit trail. Access already stopped at
    ///         `expiresAt`; this only makes the fact visible as an event.
    ///         Anyone may call it.
    function recordExpiry(uint256 id) external exists(id) {
        Consent storage c = consents[id];
        require(c.status == Status.Granted, "Consent is not active");
        require(block.timestamp >= c.expiresAt, "Not expired yet");
        c.status = Status.Expired;
        c.closedAt = c.expiresAt;
        emit ConsentExpired(id, c.principal, c.fiduciary);
        _audit(id, Action.Expired);
    }

    /// @notice Called by the gateway each time it releases data, so every
    ///         release is part of the audit trail. Reverts if consent is not valid.
    function logAccess(uint256 id) external exists(id) {
        require(msg.sender == gateway, "Only gateway");
        require(isConsentValid(id), "Consent not valid");
        Consent storage c = consents[id];
        c.accessCount += 1;
        emit DataAccessed(id, c.fiduciary, c.accessCount);
        _audit(id, Action.Accessed);
    }

    // ---------------------------------------------------------------- views

    /// @notice True only while consent is approved and inside its access period.
    function isConsentValid(uint256 id) public view exists(id) returns (bool) {
        Consent storage c = consents[id];
        return c.status == Status.Granted && block.timestamp < c.expiresAt;
    }

    /// @notice The gateway's check: is this organisation allowed to read this data now?
    function checkConsent(uint256 id, address fiduciary) external view returns (bool) {
        if (id == 0 || id > consentCount) return false;
        return consents[id].fiduciary == fiduciary && isConsentValid(id);
    }

    /// @notice Status with automatic expiry applied.
    function effectiveStatus(uint256 id) public view exists(id) returns (Status) {
        Consent storage c = consents[id];
        if (c.status == Status.Granted && block.timestamp >= c.expiresAt) {
            return Status.Expired;
        }
        return c.status;
    }

    /// @notice Full record. `status` is the effective status (expiry applied).
    function getConsent(uint256 id) external view exists(id) returns (Consent memory c) {
        c = consents[id];
        c.status = effectiveStatus(id);
    }

    function getConsentIdsByPrincipal(address principal) external view returns (uint256[] memory) {
        return idsByPrincipal[principal];
    }

    function getConsentIdsByFiduciary(address fiduciary) external view returns (uint256[] memory) {
        return idsByFiduciary[fiduciary];
    }

    // ------------------------------------------------------------- internal

    function _audit(uint256 consentId, Action action) internal {
        uint256 seq = ++auditCount;
        bytes32 prev = auditHead;
        uint64 ts = uint64(block.timestamp);
        bytes32 entryHash = keccak256(abi.encode(prev, seq, consentId, uint8(action), msg.sender, ts));
        auditHead = entryHash;
        emit AuditEntry(seq, consentId, action, msg.sender, ts, prev, entryHash);
    }

    function _isSubset(string[] calldata subset, string[] storage full) internal view returns (bool) {
        uint256 n = full.length;
        bytes32[] memory hashes = new bytes32[](n);
        for (uint256 i = 0; i < n; i++) {
            hashes[i] = keccak256(bytes(full[i]));
        }
        for (uint256 i = 0; i < subset.length; i++) {
            bytes32 h = keccak256(bytes(subset[i]));
            bool found = false;
            for (uint256 j = 0; j < n; j++) {
                if (hashes[j] == h) {
                    found = true;
                    break;
                }
            }
            if (!found) return false;
            // reject duplicates in the approved list
            for (uint256 k = 0; k < i; k++) {
                if (keccak256(bytes(subset[k])) == h) return false;
            }
        }
        return true;
    }
}
